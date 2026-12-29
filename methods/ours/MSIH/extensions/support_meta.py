"""从已见类别的五组遮蔽任务预测额外语义"""
import torch
import numpy as np
import math
from collections import Counter
from torch.nn.functional import normalize as unit


def rank(a, x):
    """按列在从小到大排列的校准行上求经验分位"""
    z = x.T.contiguous()
    # 矩阵核的舍入不应将同一输入与自己判为不等，仅内部参考分位作等值容差
    tol = 1e-10
    return ((torch.searchsorted(a, z - tol) + torch.searchsorted(a, z + tol, right=True)).to(x.dtype) * 0.5 / a.shape[1]).T


def pairunit(x):
    """分别单位化两个来源"""
    return torch.cat([unit(x[:, :512].contiguous().double()), unit(x[:, 512:].contiguous().double())], 1)


class Reference:

    def __init__(self, y, x, z, tokens, ref):
        """单独以未含遮蔽类的参考训练行建立统计量"""
        self.X = x[ref]
        self.Z = z[ref] - z[ref].mean(0)
        self.mu = self.X.mean(0)
        self.avg = y[ref].mean(0)
        a = (self.X - self.mu)[:, :512]
        self.inv = torch.linalg.inv(a.T @ a + torch.eye(512, device=x.device))
        self.proj = self.inv @ (a.T @ y[ref])
        self.count = None
        if tokens is not None:
            self.count = Counter((w for i in ref for w in tokens[i]))

    def features(self, x, tokens):
        """固定矩阵乘法的行数以免相同输入在中秩处跨越相等点"""
        values = []
        for j in range(0, len(x), 32):
            part = x[j:j + 32].contiguous()
            rows = None if tokens is None else tokens[j:j + 32]
            n = len(part)
            if n < 32:
                part = torch.cat([part, part[:1].expand(32 - n, -1)])
                if rows is not None:
                    rows = list(rows) + [rows[0]] * (32 - n)
            values.append(self.block(part, rows)[:n])
        return torch.cat(values)

    def block(self, x, tokens):
        """从输入塔到训练库取相似度，仅使用当前输入的原始文本长度与稀有度"""
        z = (x - self.mu)[:, :512]
        p = z @ self.proj + self.avg
        r = p.topk(2, 1).values
        u = p.clamp(0, 1)
        items = [-r[:, 0], -r[:, 1], r[:, 0] - r[:, 1], u.sum(1), u @ self.avg, (z @ self.inv * z).sum(1), z.norm(dim=1)]
        for bank in (self.X, self.Z):
            # 单路 B 的岭回归固定，仅比较两种近邻
            scores = x @ bank.T * 0.5
            top = scores.topk(50, 1).values
            items.extend([-top[:, 0], -top[:, :10].mean(1), -top.mean(1), top[:, 0] - top.mean(1)])
        out = torch.stack(items, 1)
        if self.count is not None:
            a = [[math.log((1 + len(self.X)) / (1 + self.count[w])) for w in row] or [0.0] for row in tokens]
            extra = [[len(v), sum(v) / len(v), max(v), sum(v)] for v in a]
            out = torch.cat([out, x.new_tensor(extra)], 1)
        return out


class Coverage:

    def __init__(self, y, x, z, tokens):
        """在阶段内交替遮蔽五组已见列，合并拟合单个岭分类器"""
        rng = np.random.default_rng(2026)
        order = np.argsort(-y.sum(0).cpu().numpy())
        pools = []
        diffs = []
        expected_diffs = []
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
            # 匹配只读剩余的可见标签，相同相似度时取平均，避免高频标签主导负例数
            labels = seen[ix]
            overlap = labels[cut:] @ labels[:cut].T
            jac = overlap / (labels[cut:].sum(1, True) + labels[:cut].sum(1) - overlap).clamp_min(1)
            best = jac.amax(1, True)
            keep = best[:, 0] > 0
            matched = (jac == best).to(x.dtype)
            diff = (u[cut:] - matched @ u[:cut] / matched.sum(1, True))[keep]
            if len(diff):
                diffs.append(diff / len(diff) ** 0.5)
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
        D = torch.cat(diffs)
        target = torch.cat([D.new_ones(len(v)) / len(v) ** 0.5 for v in diffs])
        self.mixed = torch.linalg.solve(D.T @ D + torch.eye(D.shape[1], device=x.device) * 0.1, D.T @ target)
        R = torch.cat(expected_diffs)
        self.expected = torch.linalg.solve(R.T @ R + torch.eye(R.shape[1], device=x.device) * 0.1, R.T @ target)
        print('matched rows', len(D), flush=True)
        print('pool support', len(y), len(pools), len(U), self.coef.tolist(), flush=True)
