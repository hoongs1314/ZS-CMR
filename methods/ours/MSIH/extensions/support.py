"""从同一条输入的两套冻结表征计算覆盖证据，辅助 16 位码的最后两位"""
import numpy as np
import torch
from . import joint
from ..capacity.spectral import unit
from .support_meta import Coverage, pairunit
from .support_cross import Isolated


def combine(x, l):
    """拼接两个来源的原始单塔输入"""
    return torch.cat([x.detach().cpu().float(), torch.as_tensor(l, dtype=torch.float32)], 1).contiguous()


def rank(ref, z):
    """对许可训练分布做中秩校准"""
    return (ref.searchsorted(z - 1e-10) + ref.searchsorted(z + 1e-10, 'right')) / (2 * len(ref))


def excess(x, w, mask, config=None):
    """在不同训练半边上计算宽上尾相对本行中心的偏离"""
    k = int(np.ceil(np.sqrt(len(w))))
    result = np.empty(len(x))
    stats = []
    for j in (0, 1):
        here = mask == j
        if config is None:
            data = x @ w.T
            lo, mid, hi = np.quantile(data[~here], [0.25, 0.5, 0.75], axis=0)
            scale = np.maximum((hi - lo) / 1.349, 0.005)
            stats.append((mid, scale))
            v = data[here]
        else:
            if not here.any():
                continue
            mid, scale = config[j]
            v = x[here] @ w.T
        a = (v - mid) / scale
        top = np.partition(a, -k, axis=1)[:, -k:]
        result[here] = top.mean(1) - np.median(a, axis=1)
    return (np.round(result, 10), stats)


class Support:

    def __init__(self, raws, y, tokens, params, lex):
        """只从当前阶段许可的成对图文、已见列和原文词构造两套分布"""
        y = y.double()
        self.anchors = [pairunit(h) for h in raws]
        self.d = np.random.default_rng(2026).normal(size=512)
        self.words = [unit(w - w.mean(0)) for w in lex] if lex is not None else None
        self.banks = []
        self.configs = []
        self.fit = []
        for i in (0, 1):
            v, t = (self.anchors[i], self.anchors[1 - i])
            text = tokens if i else None
            cover = Coverage(y, v, t, text)
            bank = Isolated(raws[i], y, v, t, text, cover)
            self.banks.append(bank)
            config = {}
            vals = self.read(raws[i], text, i, params[i], config)
            self.configs.append(config)
            self.fit.append(vals)
            for idx in [np.array([0]), np.arange(len(y) - 1, max(-1, len(y) - 132), -1)]:
                again = self.read(raws[i][idx], None if i == 0 else [tokens[j] for j in idx], i, params[i])
                assert np.array_equal(again[:, [0, 2, 3, 4, 5]], vals[idx][:, [0, 2, 3, 4, 5]]), np.max(abs(again - vals[idx]), axis=0)

    def read(self, raw, tokens, i, params, fit=None, *, predict=joint.probability):
        """每次只接收一个模态，并保留新增信号供核验"""
        learn = fit is not None
        state = fit if learn else self.configs[i]
        u = self.banks[i].predict(raw, tokens)
        x, l = [unit(v.numpy().astype(float)) for v in (raw[:, :512], raw[:, 512:])]
        a, b = (predict(x, params[0]), predict(l, params[1]))
        # 双精度余弦的最后几位不应决定训练行是否落在相等点。
        c = np.round((a * b).sum(1) / np.maximum(a.sum(1) * b.sum(1), 1e-20), 10)
        if learn:
            state['concentration'] = np.sort(-c)
        low = rank(state['concentration'], -c)
        e = np.zeros(len(x))
        if self.words is not None:
            proj = np.round(x @ self.d, 10)
            if learn:
                state['cut'] = np.median(proj)
            mask = proj >= state['cut']
            readings = [excess(v, w, mask, None if learn else state['lex'][j]) for j, (v, w) in enumerate(zip([x, l], self.words))]
            score = np.minimum(readings[0][0], readings[1][0])
            if learn:
                state['lex'] = [r[1] for r in readings]
                state['tail'] = [np.sort(score[mask == j]) for j in (0, 1)]
            for j in (0, 1):
                e[mask == j] = rank(state['tail'][j], score[mask == j])
        if learn:
            state['plain'] = np.sort(u + low)
            state['wide'] = np.sort(u + low + e)
        return np.column_stack([u, c, low, e, rank(state['plain'], u + low), rank(state['wide'], u + low + e)])

    def __getstate__(self):
        """封存两塔训练输入和可逆的参考行索引，避免重复记录特征"""
        import copy
        info = dict(vars(self))
        banks = []
        for i, origin in enumerate(self.banks):
            new = copy.copy(origin)
            new.ensembles = []
            for cuts, group in origin.ensembles:
                models = []
                for m in group:
                    obj = copy.copy(m)
                    assert torch.equal(m.X, self.anchors[i][m.members])
                    assert torch.equal(m.Z, self.anchors[1 - i][m.members] - m.other_mean)
                    del obj.X, obj.Z
                    models.append(obj)
                new.ensembles.append((cuts, models))
            banks.append(new)
        info['banks'] = banks
        return info

    def __setstate__(self, info):
        """仅凭存档的许可训练输入复原组外参考库"""
        self.__dict__.update(info)
        for i, b in enumerate(self.banks):
            for _, group in b.ensembles:
                for m in group:
                    m.X = self.anchors[i][m.members]
                    m.Z = self.anchors[1 - i][m.members] - m.other_mean
