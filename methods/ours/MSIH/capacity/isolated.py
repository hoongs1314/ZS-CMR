"""按单条输入选择不含自身的参考模型，并在中间距离带编码语义符号"""
import numpy as np
import torch
from torch.nn.functional import normalize
from ..coverage import Reference, rank


def bucket(raw, direction, cuts=None):
    """以双精度逐行求投影，分组边界只由训练输入提供"""
    a = raw.detach().cpu().numpy().astype('float64')
    val = np.cumsum(a * direction, axis=1)[:, -1]
    if cuts is None:
        cuts = np.quantile(val, [0.2, 0.4, 0.6, 0.8])
    return (np.searchsorted(cuts, val, side='right'), cuts)


def scalar(ref, x):
    """同值以经验分布中秩为准"""
    return rank(ref[None, :], x[:, None])[:, 0]


class Isolated:

    def __init__(self, raw, y, x, z, tokens, cover):
        """训练组外分数标定，同组样本不得进该组参考模型"""
        self.coef = cover.coef
        self.expected = cover.expected
        self.ensembles = []
        self.width = y.shape[1]
        rng = np.random.default_rng(2026)
        self.directions = rng.normal(size=(3, x.shape[1]))
        for direction in self.directions:
            ids, cuts = bucket(raw, direction)
            models = []
            for group in range(5):
                ref = np.flatnonzero(ids != group)
                ix = np.flatnonzero(ids == group)
                assert len(ix) > 0 and len(ref) > 50 and (not np.intersect1d(ix, ref).size)
                model = Reference(y, x, z, tokens, ref)
                f = model.features(x[ix], None if tokens is None else [tokens[i] for i in ix])
                model.ref = f.T.sort(1).values.contiguous()
                u = rank(model.ref, f)
                model.calib = ((u - 0.5) @ self.coef).sort().values
                model.rref = ((u - 0.5) @ self.expected).sort().values
                model.pop = f[:, 4].sort().values
                models.append(model)
            self.ensembles.append((cuts, models))
            print('group counts', np.bincount(ids).tolist(), flush=True)

    def predict(self, raw, tokens):
        """仅按本行特征分组，不使用行号或标签判断身份"""
        x = normalize(raw)
        results = []
        for direction, (cuts, models) in zip(self.directions, self.ensembles):
            ids, _ = bucket(raw, direction, cuts)
            scores = x.new_empty(len(x), self.width + 3)
            for group, model in enumerate(models):
                subset = np.flatnonzero(ids == group)
                if not len(subset):
                    continue
                idx = torch.as_tensor(subset, device=x.device)
                h = x[idx]
                f = model.features(h, None if tokens is None else [tokens[i] for i in subset])
                v = rank(model.ref, f)
                p = ((h - model.mu) @ model.proj + model.avg).clamp(0, 1)
                u = scalar(model.calib, (v - 0.5) @ self.coef)
                a = scalar(model.pop, f[:, 4])
                m = scalar(model.rref, (v - 0.5) @ self.expected)
                scores[idx] = torch.cat([p, torch.stack([u, a, m], 1)], 1)
            results.append(scores)
        out = torch.stack(results).median(0).values
        return (out[:, :self.width], *out[:, self.width:].unbind(1))
