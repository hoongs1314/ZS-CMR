"""获取训练分歧投影和两条路径的位匹配"""
from .spectral import unit, fit_prob, angular, rotate, center, quantize, binary
from scipy.optimize import linear_sum_assignment
import numpy as np


def vector(x, params, mean):
    """使用本行单塔输入和训练时固定的岭映射"""
    predictions = []
    for d, cut, items in params:
        key = np.cumsum(x * d, axis=1)[:, -1]
        groups = np.searchsorted(cut, key, side='right')
        p = np.zeros((len(x), len(items[0][2])))
        for k, (mu, proj, avg) in enumerate(items):
            dest = groups == k
            if dest.any():
                p[dest] = ((x[dest] - mu) @ proj + avg).clip(0, 1)
        predictions.append(p)
    p = np.median(predictions, axis=0)
    return (unit(np.column_stack([unit(x - mean), 0.5 * unit(p)])), p)


def fit(inputs, novel, y, width):
    """以当前阶段训练特征拟合 (width-2) 轴变换"""
    x, t = [unit(v) for v in inputs]
    params = [fit_prob(v, y) for v in [x, t]]
    mu = [v.mean(0) for v in [x, t]]
    (a, p), (b, q) = [vector(v, r, m) for v, r, m in zip([x, t], params, mu)]
    X, Y, w = angular(a, b, len(x), width)
    W = rotate(np.vstack([X, Y]), width - 2)
    C = unit(y.T @ center(unit(unit(X @ W) + unit(Y @ W))))
    matrix = w @ W
    g = np.vstack([quantize(z, pred, u, matrix, C) for z, pred, u in zip([a, b], [p, q], novel)])
    sd = np.maximum(np.sqrt(np.mean(g ** 2, axis=0)), 1e-07)
    return (dict(params=params, mu=mu, C=C, matrix=matrix, sd=sd), g / sd)


def logits(model, x, u, i):
    """不访问另一个塔的输入"""
    f, p = vector(unit(x), model['params'][i], model['mu'][i])
    return quantize(f, p, u, model['matrix'], model['C']) / model['sd']


def assignment(g, t):
    """最大化训练时对应符号一致率，统一置换保证两塔坐标相同"""
    s = binary(g).T @ binary(t) / len(g)
    ii, jj = linear_sum_assignment(-np.abs(s))
    assert len(ii) == len(jj) == g.shape[1] and np.array_equal(ii, np.arange(g.shape[1]))
    signs = binary(s[ii, jj])
    aligned = t[:, jj] * signs
    assert np.allclose(binary(t[:23]) @ binary(t[-23:]).T, binary(aligned[:23]) @ binary(aligned[-23:]).T)
    return (jj, signs, float(np.mean(np.abs(s[ii, jj]))))
