"""拟合两问各自的异常词响应与组外覆盖分位"""
import numpy as np


def parts(xs):
    """分解两组截断概率并保留共有部分"""
    p, q = [x.multiply(x).tocsr() for x in xs]
    low = p.minimum(q)
    result = [low, p - low, q - low, p, q]
    for a in result:
        a.eliminate_zeros()
        a.sort_indices()
        assert not len(a.data) or a.data.min() > 0
    return result


def ranks(ref, v):
    """按许可行的相同取值取中秩"""
    if v.ndim == 2:
        return np.column_stack([ranks(x, y) for x, y in zip(ref.T, v.T)])
    z = np.sort(ref)
    return (np.searchsorted(z, v - 1e-10) + np.searchsorted(z, v + 1e-10, 'right')) / (2 * len(z))


def key(x):
    """把词号和对数量级映到不相交区间"""
    p = np.rint(np.log(x.data) * 1000000000.0).astype(np.int64)
    assert not len(p) or (np.min(p) > -(1 << 39) and np.max(p) <= 0)
    return (x.indices.astype(np.int64) << 40) + p


def features(x, ref, take, verify=False):
    """统计正质量、总异常和按事件质量归一的异常"""
    a, b = (x[ref], x[take])
    if not b.nnz:
        return np.zeros((len(take), 3))
    y = np.sort(key(a))
    n = len(ref)
    hits = np.bincount(a.indices, minlength=x.shape[1]).cumsum()
    loc = np.searchsorted(y, key(b))
    count = hits[b.indices] - loc
    assert count.min() >= 0 and count.max() <= n
    weight = np.log1p(n) - np.log1p(count)
    owner = np.repeat(np.arange(len(take)), np.diff(b.indptr))
    t = np.bincount(owner, weights=b.data, minlength=len(take))
    w = np.bincount(owner, weights=b.data * weight, minlength=len(take))
    if verify:
        for pos in np.linspace(0, len(count) - 1, 8, dtype=int):
            col = a[:, int(b.indices[pos])].data
            gt = sum(np.rint(np.log(col) * 1000000000.0) >= np.rint(np.log(b.data[pos]) * 1000000000.0))
            assert gt == count[pos]
    return np.column_stack([t, w, np.divide(w, t, out=np.zeros_like(t), where=t > 0)])


def meta(items, Y, ix, trace):
    """在整组删类任务内估计每个统计量对应的缺失风险"""
    order = np.argsort(-Y.sum(0), kind='stable')
    rng = np.random.default_rng(2026)
    X, W, R = ([], [], [])
    for i in range(5):
        cols = order[i::5]
        pos = Y[:, cols].any(1)
        neg = rng.permutation(np.flatnonzero(~pos))
        n = len(neg) // 4
        if n < 20 or len(neg) - n < 50 or (not pos.any()):
            continue
        hold = np.r_[neg[:n], np.flatnonzero(pos)]
        ref = neg[n:]
        assert not np.intersect1d(hold, ref).size and (not Y[np.ix_(ref, cols)].any())
        assert np.array_equal(hold[n:], np.flatnonzero(pos))
        A = Y[hold][:, np.setdiff1d(order, cols)]
        data = np.column_stack([features(x, ix[ref], ix[hold]) for x in items])
        x = ranks(data[:n], data) - 0.5
        a, tag = np.unique(A, axis=0, return_inverse=True)
        tag = tag.ravel()
        seen = A.any(1)
        tgt = pos[hold]
        w = np.zeros(len(tgt))
        for sel in (seen & tgt, ~seen & tgt):
            if sel.any():
                w[sel] = 1 / sel.sum()
        w /= w.sum()
        w[:n] = 1 / n
        X.append(x)
        W.append(w)
        R.append(tgt.astype(float) - 0.5)
        out = dict(cols=cols, hold=hold, ref=ref, scores=data)
        counts = np.bincount(tag[:n], minlength=len(a))
        ids = np.flatnonzero(tgt & seen & (counts[tag] > 0))
        if len(ids):
            total = np.zeros((len(a), data.shape[1]))
            np.add.at(total, tag[:n], x[:n])
            diff = x[ids] - total[tag[ids]] / counts[tag[ids], None]
            out.update(pair=diff)
        trace.update({f'episode{i}_' + k: v for k, v in out.items()})
    assert len(X) >= 3
    x, w, r = [np.concatenate(z) for z in (X, W, R)]
    result = []
    for sel, matched in [(slice(0, 9), True), (slice(9, 15), True), (slice(0, 9), False)]:
        feat = x[:, sel]
        mat = feat.T @ (w[:, None] * feat) + np.eye(feat.shape[1]) * 0.1
        vec = feat.T @ (w * r)
        if matched:
            for name, data in trace.items():
                if name.endswith('_pair'):
                    d = data[:, sel]
                    mat += d.T @ d / len(d)
                    vec += d.mean(0)
        coef = np.linalg.solve(mat, vec)
        assert np.max(abs(mat @ coef - vec)) < 1e-12
        result.append(np.pad(coef, (sel.start, 15 - sel.stop)))
    return np.stack(result)


def vote(items, Y, ix, g):
    """按同塔训练五分组确定词元分布和预测分位"""
    trace = {}
    coef = meta(items, Y, ix, trace)
    votes = np.zeros((len(g), 3))
    observed = np.zeros((len(g), 15))
    for h in range(5):
        ref = ix[g[ix] != h]
        cal = ix[g[ix] == h]
        take = np.flatnonzero(g == h)
        assert not np.intersect1d(ref, take).size and np.isin(cal, take).all()
        data = np.column_stack([features(x, ref, take, True) for x in items])
        check = np.column_stack([features(x, ref, take[:3][::-1]) for x in items])
        assert np.allclose(check, data[:3][::-1], atol=1e-12)
        c = np.searchsorted(take, cal)
        u = ranks(data[c], data) - 0.5
        score = u @ coef.T
        votes[take] = ranks(score[c], score)
        observed[take] = data
    trace.update(coef=coef, obs=observed, vote=votes)
    return (votes, trace)
