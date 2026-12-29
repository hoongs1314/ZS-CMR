"""从已见类别的五组遮蔽任务预测额外语义"""
import torch
import numpy as np
import re, math
from collections import Counter
from torch.nn.functional import normalize as unit


def words(samples, rows):
    """只统计原始文本的自然词频，不生成类别词表或提示"""
    return [set(re.findall('\\w+', ' '.join(samples[int(i)]['texts']).lower())) for i in rows]


def rank(a, x):
    """按列在从小到大排列的校准行上求经验分位"""
    z = x.T.contiguous()
    return ((torch.searchsorted(a, z) + torch.searchsorted(a, z, right=True)) * 0.5 / a.shape[1]).T


class Reference:

    def __init__(self, y, x, z, tokens, ref):
        """单独以未含遮蔽类的参考训练行建立统计量"""
        self.X = x[ref]
        self.Z = z[ref] - z[ref].mean(0)
        self.mu = self.X.mean(0)
        self.avg = y[ref].mean(0)
        a = self.X - self.mu
        self.inv = torch.linalg.inv(a.T @ a + torch.eye(x.shape[1], device=x.device))
        self.proj = self.inv @ (a.T @ y[ref])
        self.count = None
        if tokens is not None:
            self.count = Counter((w for i in ref for w in tokens[i]))

    def features(self, x, tokens):
        """从输入塔到训练库取相似度，仅使用当前输入的原始文本长度与稀有度"""
        z = x - self.mu
        p = z @ self.proj + self.avg
        r = p.topk(2, 1).values
        u = p.clamp(0, 1)
        items = [-r[:, 0], -r[:, 1], r[:, 0] - r[:, 1], u.sum(1), u @ self.avg, (z @ self.inv * z).sum(1), z.norm(dim=1)]
        for bank in (self.X, self.Z):
            top = (x @ bank.T).topk(50, 1).values
            items.extend([-top[:, 0], -top[:, :10].mean(1), -top.mean(1), top[:, 0] - top.mean(1)])
        out = torch.stack(items, 1)
        if self.count is not None:
            a = [[math.log((1 + len(self.X)) / (1 + self.count[w])) for w in row] or [0.0] for row in tokens]
            extra = [[len(v), sum(v) / len(v), max(v), sum(v)] for v in a]
            out = torch.cat([out, x.new_tensor(extra)], 1)
        return out


class Coverage:

    def __init__(self, y, x, z, tokens, method='Budget16'):
        """在阶段内交替遮蔽五组已见列，合并拟合单个岭分类器"""
        rng = np.random.default_rng(2026)
        order = np.argsort(-y.sum(0).cpu().numpy())
        pools = []
        match = method != 'Role16'
        stratified = method in ('Keep16', 'Capacity16')
        controls = method == 'Pair16'
        diffs, expected_diffs, random_diffs = ([], [], [])
        if controls:
            perm = np.random.default_rng(2026)
        for j in range(5):
            hidden = order[j::5]
            pos = y[:, hidden].any(1).cpu().numpy()
            seen = y[:, np.setdiff1d(order, hidden)]
            neg = rng.permutation(np.flatnonzero(~pos))
            cut = len(neg) // 4
            if cut < 20 or len(neg) - cut < 50 or (not pos.any()):
                continue
            ix = np.r_[neg[:cut], np.flatnonzero(pos)]
            model = Reference(seen, x, z, tokens, neg[cut:])
            v = model.features(x[ix], None if tokens is None else [tokens[i] for i in ix])
            u = rank(v[:cut].T.sort(1).values.contiguous(), v)
            mix = seen[ix].any(1).cpu().numpy()
            tgt = pos[ix]
            w = np.zeros(len(ix))
            for mask in (mix & tgt, ~mix & tgt):
                if mask.any():
                    w[mask] = 1 / mask.sum()
            w[tgt] /= w.sum()
            w[:cut] = 1 / cut
            pools.append((u, x.new_tensor(tgt), x.new_tensor(w)))
            if not match:
                continue
            # 匹配只读剩余的可见标签，相同相似度时取平均，避免高频标签主导负例数
            labels = seen[ix]
            overlap = labels[cut:] @ labels[:cut].T
            jac = overlap / (labels[cut:].sum(1, True) + labels[:cut].sum(1) - overlap).clamp_min(1)
            best = jac.amax(1, True)
            keep = best[:, 0] > 0
            matched = (jac == best).float()
            diff = (u[cut:] - matched @ u[:cut] / matched.sum(1, True))[keep]
            if not len(diff):
                continue
            diffs.append(diff / len(diff) ** 0.5)
            if controls:
                # 在标签数量相同的纯负例内打乱身份，保留各正例匹配的数量
                counts = labels[:cut].sum(1).cpu().numpy()
                idx = np.arange(cut)
                for size in np.unique(counts):
                    mask = counts == size
                    idx[mask] = perm.permutation(idx[mask])
                control = (u[cut:] - matched @ u[idx] / matched.sum(1, True))[keep]
                random_diffs.append(control / len(diff) ** 0.5)
            if stratified:
                # 用各标签数量组的均值代替枚举所有内部置换
                counts = labels[:cut].sum(1)
                pooled = u[:cut].clone()
                for size in torch.unique(counts):
                    mask = counts == size
                    pooled[mask] = u[:cut][mask].mean(0)
                other = (u[cut:] - matched @ pooled / matched.sum(1, True))[keep]
                expected_diffs.append((diff + other) * (0.5 / len(diff) ** 0.5))
        assert len(pools) >= 3
        U, T, W = [torch.cat(a) for a in zip(*pools)]
        C = (U - 0.5) * W[:, None]
        self.coef = torch.linalg.solve(C.T @ (U - 0.5) + torch.eye(U.shape[1], device=x.device) * 0.1, C.T @ (T - 0.5))
        self.fields = [('coef', 'calib')]
        if match:
            if not diffs:
                raise ValueError('没有可用的同背景匹配')
            D = torch.cat(diffs)
            target = torch.cat([D.new_ones(len(v)) / len(v) ** 0.5 for v in diffs])
            self.mixed = torch.linalg.solve(D.T @ D + torch.eye(D.shape[1], device=x.device) * 0.1, D.T @ target)
            print('matched rows', len(D), flush=True)
            self.fields.append(('mixed', 'mref'))
        if stratified:
            R = torch.cat(expected_diffs)
            self.expected = torch.linalg.solve(R.T @ R + torch.eye(R.shape[1], device=x.device) * 0.1, R.T @ target)
            self.fields.append(('expected', 'rref'))
        if controls:
            R = torch.cat(random_diffs)
            self.random = torch.linalg.solve(R.T @ R + torch.eye(R.shape[1], device=x.device) * 0.1, R.T @ target)
            signs = D.new_tensor(perm.choice([-1.0, 1.0], size=len(D)))
            self.flipped = torch.linalg.solve(D.T @ D + torch.eye(D.shape[1], device=x.device) * 0.1, D.T @ (target * signs))
            self.fields.extend([('random', 'rref'), ('flipped', 'fref')])
        self.refs = []
        parts = np.array_split(rng.permutation(len(y)), 5)
        for j, ix in enumerate(parts):
            use = np.concatenate([a for k, a in enumerate(parts) if j != k])
            model = Reference(y, x, z, tokens, use)
            f = model.features(x[ix], None if tokens is None else [tokens[i] for i in ix])
            model.ref = f.T.sort(1).values.contiguous()
            u = rank(model.ref, f)
            for name, field in self.fields:
                setattr(model, field, ((u - 0.5) @ getattr(self, name)).sort().values)
            self.refs.append(model)

    def predict(self, x, tokens):
        """按各组独立标定，再对同一信号的五组分位取中值。"""
        scores = [[] for _ in self.fields]
        for model in self.refs:
            feats = model.features(unit(x), tokens)
            u = rank(model.ref, feats)
            for values, (name, field) in zip(scores, self.fields):
                z = (u - 0.5) @ getattr(self, name)
                values.append(rank(getattr(model, field)[None, :], z[:, None])[:, 0])
        return tuple((torch.stack(values).median(0).values for values in scores))

    def snapshot(self):
        """保存当前方法实际拟合的系数和单塔参考库。"""
        return dict(refs=[vars(ref) for ref in self.refs], **{key: getattr(self, key) for key, _ in self.fields})
