"""用两套冻结骨干的交叉图文证据拟合共享内容轴"""
from ..capacity.spectral import unit, fit_prob, rotate, center
from scipy.linalg import eigh
import numpy as np
from . import natural


def probability(x, params):
    """按本塔在训练时锁定的输入分组作预测"""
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
    return np.median(predictions, axis=0)


def vector(x, l, params, mu, predict=probability):
    """两套内容向量平分能量，只有预测共同支持的类别提供加性校正"""
    assert x.shape[1] == 512 and l.shape == (len(x), 768)
    a = predict(x, params[0])
    b = predict(l, params[1])
    f = np.column_stack([unit(x - mu[0]) / np.sqrt(2), unit(l - mu[1]) / np.sqrt(2), 0.5 * unit(a)]) / np.sqrt(1.25)
    c = (a * b).sum(1) / np.maximum(1e-20, a.sum(1) * b.sum(1))
    return (f, np.sqrt(a * b), c)


def split(f):
    """把双骨干输入拆成两个训练证据来源"""
    left = f.copy()
    right = f.copy()
    left[:, :512] *= 2
    left[:, 512:1280] = 0
    right[:, 512:1280] *= 2
    right[:, :512] = 0
    assert np.array_equal((left + right) * 0.5, f)
    return (left, right)


def covariance(x, y):
    """求训练配对的对称交叉矩和分歧矩阵"""
    c = x.T @ y / len(y)
    return ((c + c.T) * 0.5, (x - y).T @ (x - y) / len(y))


def quantize(f, p, u, matrix, C):
    """单塔投影后按新颖度衰减双路校正信号"""
    return unit(f @ matrix) + 0.65 * np.sqrt(p.max(1, keepdims=True)) * (1 - u[:, None]) * unit(p @ C)


def percentile(ref, v):
    """按固定训练中秩读出经验分位"""
    return (np.searchsorted(ref, v) + np.searchsorted(ref, v, 'right')) / (2 * len(ref))


def calibrate(f, p, c, u, matrix, C, state=None):
    """用已见预测的集中程度分配投影能量并补充异常分位"""
    raw = f @ matrix
    label = f[:, 1280:] @ matrix[1280:]
    if state is None:
        center0 = label.mean(0)
        energy = ((label - center0) ** 2).sum(1)
        mean = np.average(c, weights=energy)
        ref = np.sort(-c)
        ranks = np.sort((u + percentile(ref, -c)) * 0.5)
        state = dict(center=center0, mean=mean, ref=ref, ranks=ranks)
        assert mean > 0 and np.allclose(energy @ (c / mean), energy.sum())
    shift = label - state['center']
    scale = np.sqrt(c / state['mean'])
    hidden = unit(raw - shift + shift * scale[:, None])
    output = hidden + 0.65 * np.sqrt(p.max(1, keepdims=True)) * (1 - u[:, None]) * unit(p @ C)
    degree = percentile(state['ref'], -c)
    flag = percentile(state['ranks'], (u + degree) * 0.5)
    return (output, flag, state)


def fit(inputs, views, novel, y, word, bits):
    """只用本阶段训练图文及许可列学习交叉投影"""
    pairs = [[unit(a), unit(l)] for a, l in zip(inputs, views)]
    params = [[fit_prob(f, y) for f in group] for group in pairs]
    mu = [[f.mean(0) for f in group] for group in pairs]
    (a, p, ca), (b, q, cb) = [vector(*group, r, m) for group, r, m in zip(pairs, params, mu)]
    i, k = split(a)
    j, l = split(b)
    _, D0 = covariance(a, b)
    (s1, d1), (s2, d2) = (covariance(i, l), covariance(k, j))
    A = (s1 + s2) * 0.5
    B = (d1 + d2) * 0.5 + np.eye(len(A)) * (np.trace(D0) / len(D0))
    d, w = eigh(A, B, subset_by_index=[len(A) - bits, len(A) - 1])
    assert d[0] > 0 and np.allclose(w.T @ B @ w, np.eye(bits), atol=1e-07)
    X, Y = (unit(a @ w), unit(b @ w))
    W = rotate(np.vstack([X, Y]), bits - 2)
    C = unit(y.T @ center(unit(unit(X @ W) + unit(Y @ W))))
    matrix = w @ W
    result = [calibrate(z, pred, c, u, matrix, C) for z, pred, c, u in zip([a, b], [p, q], [ca, cb], novel)]
    g = np.vstack([t[0] for t in result])
    sd = np.maximum(np.sqrt(np.mean(g ** 2, axis=0)), 1e-07)
    states = [t[2] for t in result]
    language = natural.prepare(y, pairs, [p, q], C, result, word)
    return (dict(language=language, params=params, mu=mu, C=C, matrix=matrix, sd=sd, calibration=states), g / sd)


def logits(model, x, view, u, i, scales, local, predict=probability):
    """对待编码的每行只读本塔输入及固定训练结果"""
    f, p, c = vector(unit(x), unit(view), model['params'][i], model['mu'][i], predict)
    g, r, _ = calibrate(f, p, c, u, model['matrix'], model['C'], model['calibration'][i])
    main, paid, delta, comp, first, second = natural.apply(model['language'], i, p, model['C'], g, r, x, view, 0 in scales, local[:2] if i == 0 and local is not None else local)
    # 只改变 0 档读出，保留原已见增量和中心化前的训练对齐
    prob_large = predict(unit(view), model['params'][i][1])
    if i == 0 and 'spatial' in model and (0 in scales):
        b, l = local[2:]
        mb, ml = model['spatial']
        new = f.copy()
        for target, h, mu in [(slice(512), b, mb), (slice(512, 1280), l, ml)]:
            new[:, target] = unit(f[:, target] * np.sqrt(2.5) + unit(h - mu)) / np.sqrt(2.5)
        alt, check, _ = calibrate(new, p, c, u, model['matrix'], model['C'], model['calibration'][i])
        assert np.array_equal(check, r)
        moved = main + (alt - g)
    else:
        moved = main
    if 'full_g' in model:
        model['full_g'][i].append(g / model['sd'])
    if 'answer' in model:
        from .responses.answers import observation
        model['answer'][i].append(observation(x, moved if moved is not None else g, p))
    if 'collect' in model:
        model['collect'][i].append(np.stack([g, delta, comp, second, moved]))
    return (g / model['sd'], r, main, paid, first, second, prob_large, moved)
