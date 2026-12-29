"""单模态估计候选相关性和训练分布偏离程度"""
from .coverage import Coverage
from .keep import order
import torch
from torch import nn
from torch.nn.functional import normalize as unit


def rank(ref, x):
    """以当前训练行的经验分布给同值取中秩"""
    x = x.contiguous()
    return (torch.searchsorted(ref, x) + torch.searchsorted(ref, x, right=True)).float() / (2 * len(ref))


class Bank(nn.Module):
    """用五份交叉预测校准低已见响应与额外内容"""

    def __init__(self, x, y):
        """全部标尺仅由本阶段图文训练行独立拟合"""
        super().__init__()
        self.register_buffer('prior', y.mean(0))
        k = torch.randperm(len(y), generator=torch.Generator().manual_seed(2026)).to(x.device) % 5
        vals = torch.empty(len(y), 3, device=x.device)
        for j in range(5):
            keep = k != j
            base = x[keep].mean(0)
            z = x[keep] - base
            inv = torch.linalg.inv(z.T @ z + torch.eye(x.shape[1], device=x.device))
            avg = y[keep].mean(0)
            proj = inv @ (z.T @ (y[keep] - avg))
            for name, arr in [('base', base), ('inv', inv), ('avg', avg), ('proj', proj)]:
                self.register_buffer(name + str(j), arr)
            vals[~keep] = self.predict(x[~keep], j)[1]
        for i in range(3):
            self.register_buffer('ref' + str(i), vals[:, i].sort().values)
        a, b = self.percentiles(vals)
        self.register_buffer('novel', b.sort().values)
        b = rank(self.novel, b)
        self.register_buffer('common', (a + b).sort().values)
        self.register_buffer('relative', (b - a).sort().values)

    def predict(self, x, j):
        """计算已见标签概率和候选覆盖度、负峰值、残差能量"""
        z = x - getattr(self, 'base' + str(j))
        y = z @ getattr(self, 'proj' + str(j)) + getattr(self, 'avg' + str(j))
        err = (z @ getattr(self, 'inv' + str(j)) * z).sum(1)
        p = y.clamp(0, 1)
        return (p, torch.stack([p @ self.prior, -y.amax(1), err], 1))

    def percentiles(self, v):
        """均衡负峰值与未解释能量的量纲"""
        return (rank(self.ref0, v[:, 0]), 0.5 * (rank(self.ref1, v[:, 1]) + rank(self.ref2, v[:, 2])))

    def forward(self, x):
        """按同一规则处理所有未知输入"""
        pairs = [self.predict(unit(x), j) for j in range(5)]
        p, v = [torch.stack(u).mean(0) for u in zip(*pairs)]
        a, b = self.percentiles(v)
        b = rank(self.novel, b)
        return (p, b, rank(self.common, a + b), rank(self.relative, b - a))


class Head(nn.Module):

    def __init__(self, data, cols, device, tokens, bits, method):
        """只使用该阶段已见列和训练特征"""
        super().__init__()
        self.method = method
        y = data.tensors[4][:, cols].float().to(device)
        v, t = [unit(u.to(device)) for u in data.tensors[2:4]]
        self.cover = [Coverage(y, v, t, None, method), Coverage(y, t, v, tokens, method)]
        self.bank = nn.ModuleList([Bank(unit(u.to(device)), y) for u in data.tensors[2:4]])
        self.register_buffer('centers', torch.zeros(len(cols), bits, device=device))
        self.register_buffer('weak', torch.zeros(5 if method in ('Keep16', 'Pair16') else 4, dtype=torch.long, device=device))
        if method == 'Keep16':
            self.register_buffer('aligned', torch.zeros_like(self.weak))
        self.cols = cols

    @torch.no_grad()
    def refresh(self, models, data, device):
        """更新当前模型的已见码方向与两塔对齐最弱的位"""
        y = data.tensors[4][:, self.cols].float().to(device)
        h = []
        for i, m in enumerate(models):
            m.eval()
            a, x = (data.tensors[i], data.tensors[2 + i])
            h.append(unit(torch.cat([m(a[j:j + 128].to(device), x[j:j + 128].to(device))[0] for j in range(0, len(y), 128)])))
        z = unit(h[0] + h[1])
        self.centers.copy_(unit(y.T @ (z - z.mean(0))))
        self.weak.copy_((h[0] * h[1]).mean(0).argsort()[:len(self.weak)])
        if self.method != 'Keep16':
            return
        # 使用本轮校准后的训练原码评估保留哪些位
        inputs = [unit(x.to(device)) for x in data.tensors[2:4]]
        signs = []
        for i, x in enumerate(inputs):
            p = self.bank[i](x)[0]
            b = h[i] + 0.65 * p.amax(1, keepdim=True).sqrt() * unit(p @ self.centers)
            signs.append((b >= 0).float() * 2 - 1)
        self.aligned.copy_(order(*signs, y, unit(inputs[0] + inputs[1])))

    def forward(self, h, x, i, scales, q, tokens):
        """编码共享价值与偏好差，只修改指定数量的位"""
        p = self.bank[i](x)[0]
        base = unit(h) + 0.65 * p.amax(1, keepdim=True).sqrt() * unit(p @ self.centers)
        assert torch.isfinite(base).all()
        scores = self.cover[i].predict(x, tokens)
        seen = rank(self.bank[i].ref0, p @ self.bank[i].prior)
        if self.method == 'Keep16':
            return self.keep_codes(base, scales, q, seen, *scores)
        if self.method == 'Role16':
            peak = rank(self.bank[i].ref1, -p.amax(1))
            flags = role_flags(q, seen, peak, *scores)
        elif self.method == 'Pair16':
            flags = pair_flags(scales, q, seen, *scores)
        else:
            flags = budget_flags(scales, q, seen, *scores)
        result = {}
        for a in scales:
            code = (h if a == 0 else base) >= 0
            if a in flags:
                code[:, self.weak[:len(flags[a])]] = torch.stack(flags[a], 1)
            result[a] = (2 * code.to(torch.int8) - 1).cpu()
        return result

    def keep_codes(self, base, scales, q, seen, u, m, expected):
        """根据训练语义选择保留位，并沿用分层匹配的原档位。"""
        result = {}
        for j in scales:
            idx = j % 5
            signal = expected if j // 5 % 2 else m
            replace = self.aligned if j >= 10 else self.weak
            common = [seen, 0.5 * (seen + signal), signal, signal, seen][idx]
            desire = torch.maximum(u, signal) if idx in (2, 3) else u
            flags = [
                q | (common >= 0.5),
                torch.where(q, desire >= 0.3, u >= 0.65),
                torch.where(q, desire >= 0.5, u >= 0.82),
            ]
            if idx == 3:
                flags.append(torch.where(q, desire >= 0.7, u >= 0.94))
            if idx == 4:
                flags.extend([q | (signal >= 0.75), torch.where(q, torch.maximum(u, signal) >= 0.6, signal >= 0.75)])
            code = base >= 0
            code[:, replace[:len(flags)]] = torch.stack(flags, 1)
            result[j] = (2 * code.to(torch.int8) - 1).cpu()
        return result


def role_flags(q, a, peak, u):
    """保留角色分离的原始对照，正式配置为 A 档。"""
    sa = q | (a >= 0.5)
    hi = torch.where(q, u >= 0.5, u >= 0.82)
    lo = torch.where(q, u >= 0.3, u >= 0.65)
    sd = torch.where(q, peak < 0.85, a >= 0.5)
    # 两个相同的候选位，查询取相反符号时，内积贡献恰好相消
    flags = {
        2: [sa, lo, hi],
        3: [sd, lo, hi],
        4: [q | (a + u >= 1.0), torch.where(q, u >= 0.65, u >= a), hi],
        5: [sa, sd, q | (u >= 0.75), torch.where(q, u >= 0.55, u >= 0.75)],
    }
    return flags


def budget_flags(scales, q, seen, u, m):
    """联合调节候选首位、查询偏好和第四位。"""
    flags = {}
    for j in scales:
        if j < 2:
            continue
        weight = (j - 2) / 4
        desire = torch.maximum(u, weight * m)
        # 匹配权重越大，越允许清晰已见背景下出现额外语义
        flags[j] = [
            q | ((1 - weight) * seen + weight * m >= 0.5),
            torch.where(q, desire >= 0.3, u >= 0.65),
            torch.where(q, desire >= 0.5, u >= 0.82),
        ]
        if weight > 0.5:
            flags[j].append(torch.where(q, desire >= 0.7, u >= 0.94))
    return flags


def pair_flags(scales, q, seen, u, m, r, f):
    """分开控制首位、偏好和额外位，保留置乱对照。"""
    flags = {}
    for j in scales:
        if j < 2:
            continue
        # 固定次序：首位来源，查询偏好，是否多用一位
        mode = j if j <= 13 else 2 if j == 16 else 13
        signal = r if j == 14 else f if j == 15 else m
        common = (seen, (seen + signal) * 0.5, signal)[(mode - 2) // 4]
        desire = torch.maximum(u, signal) if (mode - 2) // 2 % 2 else u
        flags[j] = [
            q | (common >= 0.5),
            torch.where(q, desire >= 0.3, u >= 0.65),
            torch.where(q, desire >= 0.5, u >= 0.82),
        ]
        if mode % 2:
            flags[j].append(torch.where(q, desire >= 0.7, u >= 0.94))
        if j == 16:
            # 查询证据不强时，两位内积相消，避免把不确定当负例
            flags[j].extend([q | (m >= 0.75), torch.where(q, torch.maximum(u, m) >= 0.6, m >= 0.75)])
    return flags


@torch.no_grad()
def encode(models, loader, device, head, scales, queries, tokens):
    """独立逐模态前向，不读取配对标签或另一塔特征"""
    for m in models:
        m.eval()
    out = {a: [[], []] for a in scales}
    start = 0
    for batch in loader:
        ia, ta, ig, tg = batch[:4]
        role = torch.arange(start, start + len(ia), device=device) < queries
        start += len(ia)
        for i, (heads, x) in enumerate(((ia, ig), (ta, tg))):
            x = x.to(device)
            h = models[i](heads.to(device), x)[0]
            if not torch.isfinite(h).all():
                raise ValueError('哈希输出非有限')
            for a, c in head(h, x, i, scales, role, None if i == 0 else tokens[start - len(ia):start]).items():
                out[a][i].append(c)
    return {a: [torch.cat(parts).numpy() for parts in sides] for a, sides in out.items()}
