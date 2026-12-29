"""历史 16 位响应方案的固定子批和求和路径。"""
import numpy as np
import torch
from torch.nn.functional import normalize
from ...capacity.isolated import bucket, scalar
from ...coverage import rank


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
                p[dest] = (np.einsum('ij,jk->ik', x[dest] - mu, proj, optimize=False) + avg).clip(0, 1)
        predictions.append(p)
    return np.median(predictions, axis=0)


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
            score = np.einsum('ij,j->i', x[use] - mu, w, optimize=False)
            out[use] = (np.searchsorted(cal, score) + np.searchsorted(cal, score, side='right')) / (2.0 * len(cal))
        values.append(out)
    return np.median(values, axis=0)


def predict(self, raw, tokens):
    """按原组外模型和固定子批计算测试时的中秩"""
    x = raw
    results = []
    for direction, (cuts, models) in zip(self.directions, self.ensembles):
        ids, _ = bucket(raw, direction, cuts)
        scores = x.new_empty(len(x), self.width + 3)
        for group, model in enumerate(models):
            subset = np.flatnonzero(ids == group)
            if not len(subset):
                continue
            idx = torch.as_tensor(subset, device=x.device)
            # 仅往末尾补本组的末行作为无效占位，消除矩阵算法对行数的依赖。
            count = len(subset)
            assert 0 < count <= 48
            filled = np.pad(subset, (0, 48 - count), mode='edge')
            h = normalize(raw[torch.as_tensor(filled, device=raw.device)])
            f = model.features(h, None if tokens is None else [tokens[i] for i in filled])
            v = rank(model.ref, f)
            p = ((h - model.mu) @ model.proj + model.avg).clamp(0, 1)
            u = scalar(model.calib, (v - 0.5) @ self.coef)
            a = scalar(model.pop, f[:, 4])
            m = scalar(model.rref, (v - 0.5) @ self.expected)
            scores[idx] = torch.cat([p, torch.stack([u, a, m], 1)], 1)[:count]
        results.append(scores)
    out = torch.stack(results).median(0).values
    return (out[:, :self.width], *out[:, self.width:].unbind(1))
