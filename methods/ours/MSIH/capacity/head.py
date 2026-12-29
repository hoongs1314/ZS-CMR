"""单模态估计候选相关性和训练分布偏离程度"""
from ..keep import order
from .isolated import Isolated
from ..coverage import Coverage
import torch
from torch import nn
from torch.nn.functional import normalize as unit
from . import joint, degree as capacity


def cpu(v):
    """保留冻结输入原精度并在 CPU 计算训练分解"""
    return v.detach().cpu().numpy().astype('float64')


class Head(nn.Module):

    def __init__(self, data, cols, device, tokens, bits, *, projection=joint.fit):
        """只使用该阶段已见列和训练特征"""
        super().__init__()
        self.bits = bits
        y = data.tensors[4][:, cols].float().to(device)
        v, t = [unit(u.to(device)) for u in data.tensors[2:4]]
        self.cover = [Coverage(y, v, t, None, 'Capacity16'), Coverage(y, t, v, tokens, 'Capacity16')]
        self.fit_stats = []
        self.register_buffer('centers', torch.zeros(len(cols), self.bits, device=device))
        self.register_buffer('weak', torch.zeros(5, dtype=torch.long, device=device))
        self.register_buffer('aligned', torch.zeros_like(self.weak))
        self.cols = cols
        self.isolated = []
        self.iso_p = []
        for i, (a, b) in enumerate(((v, t), (t, v))):
            raw = data.tensors[2 + i].to(device)
            text = None if i == 0 else tokens
            bank = Isolated(raw, y, a, b, text, self.cover[i])
            self.isolated.append(bank)
            values = bank.predict(raw, text)
            self.iso_p.append(values[0])
            self.fit_stats.append(values)
        # 各方案只拟合一次投影。默认沿用单骨干 Capacity16。
        self.spectral, self.g = projection(
            [cpu(t) for t in data.tensors[2:4]],
            [cpu(v[1]) for v in self.fit_stats],
            cpu(y),
            bits,
        )
        self.degree, self.removed, self.correlation, self.rank = capacity.build(
            [cpu(t) for t in data.tensors[2:4]],
            cpu(y),
            self.g,
        )
        self.axes = [i for i in range(self.bits - 2) if i != self.removed]
        self.register_buffer('content_index', torch.zeros(self.bits - 3, dtype=torch.long, device=device))
        self.register_buffer('content_sign', torch.ones(self.bits - 3, device=device))
        print('rank and coverage', self.rank, self.removed, self.correlation.tolist(), flush=True)
        self.register_buffer('selected', torch.zeros(self.bits - 3, dtype=torch.long, device=device))
        self.register_buffer('rms', torch.ones(self.bits - 3, device=device))
        self.register_buffer('perm', torch.zeros(3, self.bits - 2, dtype=torch.long, device=device))
        self.register_buffer('sign', torch.ones(3, self.bits - 2, device=device))
        self.stats = {}

    def priority(self, a, m):
        """按同一组外参考估计入库样本的平均价值"""
        return [a, (a + m) * 0.5, m]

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
        self.weak.copy_((h[0] * h[1]).mean(0).argsort()[:5])
        # 使用本轮校准后的训练原码评估保留哪些位
        inputs = [unit(x.to(device)) for x in data.tensors[2:4]]
        defined = [h[i] + 0.65 * p.amax(1, keepdim=True).sqrt() * unit(p @ self.centers) for i, p in enumerate(self.iso_p)]
        bits = [(z >= 0).float() * 2 - 1 for z in defined]
        drop = order(*bits, y, unit(inputs[0] + inputs[1]))[:3]
        self.selected.copy_(torch.arange(self.bits, device=device)[~torch.isin(torch.arange(self.bits, device=device), drop)])
        t = torch.cat(defined, 0)[:, self.selected]
        self.rms.copy_(t.square().mean(0).sqrt().clamp_min(1e-07))
        a = torch.cat([r[2] for r in self.fit_stats])
        m = torch.cat([r[3] for r in self.fit_stats])
        matched, content_sign, quality_content = joint.assignment(self.g[:, self.axes], cpu(t / self.rms))
        self.content_index.copy_(torch.as_tensor(matched, device=device))
        self.content_sign.copy_(torch.as_tensor(content_sign, device=device))
        print(self.bits - 3, 'axis agreement', quality_content, flush=True)
        for j, value in enumerate(self.priority(a, m)):
            last = (value >= 0.5).float() * 2 - 1
            target = torch.cat([t / self.rms, last[:, None]], 1)
            idx, sign, quality = joint.assignment(self.g, cpu(target))
            self.perm[j].copy_(torch.as_tensor(idx, device=device))
            self.sign[j].copy_(torch.as_tensor(sign, device=device))
            print('assignment', j, quality, idx.tolist(), sign.tolist(), flush=True)

    def forward(self, h, x, i, scales, q, tokens):
        """按单条输入执行两路对齐，不添加码外排序信息"""
        p, u, a, m = self.isolated[i].predict(x, tokens)
        flags = torch.stack([torch.where(q, u >= 0.3, u >= 0.65), torch.where(q, u >= 0.5, u >= 0.82)], 1)
        base = unit(h) + 0.65 * p.amax(1, keepdim=True).sqrt() * unit(p @ self.centers)
        target = base[:, self.selected] / self.rms
        g = torch.from_numpy(joint.logits(self.spectral, cpu(x), cpu(u), i)).to(x.device)
        if max(scales) >= 7:
            delta = capacity.estimate(capacity.unit(cpu(x)), self.degree[i])
            dedicated = q | torch.as_tensor(delta >= 0.5, device=x.device)
            content = g[:, self.axes]
            paired_content = target[:, self.content_index]
        vals = self.priority(a, m)
        results = {}
        for j in scales:
            if j >= 7:
                if j == 7:
                    state = content >= 0
                elif j == 8:
                    state = content + paired_content * self.content_sign >= 0
                elif j == 9:
                    state = (paired_content >= 0) == (self.content_sign > 0)
                else:
                    raise ValueError(j)
                bits = torch.cat([state, dedicated[:, None]], 1)
            elif j == 0:
                bits = g >= 0
            else:
                z = (j - 1) % 3
                last = (q | (vals[z] >= 0.5)).float() * 2 - 1
                raw = torch.cat([target, last[:, None]], 1)
                paired = raw[:, self.perm[z]]
                if j <= 3:
                    bits = g + paired * self.sign[z] >= 0
                else:
                    bits = (paired >= 0) == (self.sign[z] > 0)
            out = torch.cat([bits, flags], 1)
            results[j] = (2 * out.to(torch.int8) - 1).cpu()
        self.stats[i] = self.stats.get(i, torch.zeros(3, dtype=torch.long, device=x.device)) + torch.stack([q.sum(), (~q).sum(), flags.sum()])
        return results

    def export(self):
        """保存组外参考和由本阶段训练行拟合的分解。"""
        isolated = [
            dict(directions=torch.from_numpy(b.directions),
                 ensembles=[(cuts.tolist(), [vars(m) for m in group]) for cuts, group in b.ensembles])
            for b in self.isolated
        ]
        return dict(axes=self.axes, spectral=self.spectral, degree=self.degree, removed=self.removed,
                    correlation=self.correlation.tolist(), effective_rank=self.rank, isolated=isolated)
