"""依据训练监督的有效秩决定覆盖信息是否需要独立位置"""
import numpy as np
from .spectral import binary, unit


def effective(y):
    """用训练列协方差谱的熵计算有效秩"""
    v = y - y.mean(0)
    eig = np.linalg.eigvalsh(v.T @ v)
    p = eig[eig > 1e-10]
    p = p / p.sum()
    return float(np.exp(-p @ np.log(p)))


def degree(x, y):
    """把和其他行至少共享一类的比例拟合到单塔输入"""
    rng = np.random.default_rng(2026)
    fits = []
    for d in rng.normal(size=(3, x.shape[1])):
        value = np.cumsum(x * d, axis=1)[:, -1]
        cut = np.quantile(value, [0.2, 0.4, 0.6, 0.8])
        groups = np.searchsorted(cut, value, side='right')
        params = []
        for k in range(5):
            ref = np.flatnonzero(groups != k)
            ix = np.flatnonzero(groups == k)
            assert len(ix) > 0 and (not np.intersect1d(ref, ix).size)
            z = y[ref]
            target = ((z @ z.T > 0).sum(1) - 1) / (len(ref) - 1)
            mu = x[ref].mean(0)
            v = x[ref] - mu
            w = np.linalg.solve(v.T @ v + np.eye(512), v.T @ (target - target.mean()))
            cal = np.sort((x[ix] - mu) @ w)
            params.append((mu, w, cal))
        fits.append((d, cut, params))
    return fits


def estimate(x, fits):
    """由本塔输入计算组外分位，等值用中秩"""
    values = []
    for d, cut, params in fits:
        key = np.cumsum(x * d, axis=1)[:, -1]
        groups = np.searchsorted(cut, key, side='right')
        out = np.empty(len(x))
        for k, (mu, w, cal) in enumerate(params):
            use = groups == k
            if not use.any():
                continue
            score = (x[use] - mu) @ w
            out[use] = (np.searchsorted(cal, score) + np.searchsorted(cal, score, side='right')) / (2.0 * len(cal))
        values.append(out)
    return np.median(values, axis=0)


def build(inputs, y, g):
    """使专位取代和它的训练符号关联最强的位置"""
    fits = []
    code = []
    for raw in inputs:
        x = unit(raw)
        model = degree(x, y)
        fits.append(model)
        code.append(binary(estimate(x, model) - 0.5))
    corr = np.concatenate(code) @ binary(g) / len(g)
    return (fits, int(abs(corr).argmax()), corr, effective(y))
