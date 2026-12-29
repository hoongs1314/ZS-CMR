"""SpatialEvidence16 与 DualPool16 的单模态读出。输入必须由调用方按阶段提供。"""
import numpy as np
import torch
from torch.nn.functional import normalize as unit
from ..capacity.head import Head as CapacityHead, cpu
from ..capacity import degree as capacity
from . import joint
from .support import Support, combine


def tail_flags(q, common, span, m, supported, vals, j):
    """按 FlagBudget16 的中档规则编码候选，双池可为零档单独传入宽上尾。"""
    if j >= 7:
        return common
    current = span if j == 0 else common
    high = current[:, 1]
    middle = (~q) & (~high) & (current[:, 0] | (m >= 0.5))
    prefer = supported if j == 0 else supported | (vals[(j - 1) % 3] >= 0.5)
    return torch.stack([q | high | (middle & prefer), high | (middle & ~prefer)], 1)


class SpatialHead(CapacityHead):

    def __init__(self, data, cols, device, tokens, bits, views, word, dual_pool=False, wide=True):
        """以本阶段两套训练特征拟合投影，双池只作用于末两位。"""

        def project(inputs, novel, y, width):
            """用相同码长替换单骨干投影，避免重复拟合。"""
            return joint.fit(inputs, views, novel, y, word, width)
        super().__init__(data, cols, device, tokens, bits, projection=project)
        self.pool = None
        if dual_pool:
            y = data.tensors[4][:, cols].float()
            raws = [combine(data.tensors[2 + i], views[i]) for i in (0, 1)]
            self.pool = Support(raws, y, tokens, self.spectral['params'], word[0] if wide else None)
        if len(views[2]) == 4:
            self.spectral['spatial'] = [u.mean(0) for u in views[2][2:]]

    def export(self):
        """附加双池所用组外状态。"""
        return dict(super().export(), pool=self.pool)

    def forward(self, h, x, i, scales, q, tokens, view, local, *, fixed_batch=False):
        """按单条输入执行两路对齐，不添加码外排序信息"""
        # 仅 16 位响应路径在正式推理中固定子批。保持原方法的训练读出。
        if fixed_batch:
            from .responses import stable
            if self.bits != 16 or self.pool is None:
                raise ValueError("固定子批供 16 位双池响应读出使用")
            p, u, a, m = stable.predict(self.isolated[i], x, tokens)
            predict, estimate = stable.probability, stable.estimate
        else:
            p, u, a, m = self.isolated[i].predict(x, tokens)
            predict, estimate = joint.probability, capacity.estimate
        base = unit(h) + 0.65 * p.amax(1, keepdim=True).sqrt() * unit(p @ self.centers)
        target = base[:, self.selected] / self.rms
        transformed, ranks, main, paid, first_help, second_help, p_large, moved = joint.logits(
            self.spectral, cpu(x), view, cpu(u), i, scales, local, predict
        )
        fused = 0.5 * (p + torch.as_tensor(p_large, device=x.device, dtype=p.dtype))
        newbase = unit(h) + 0.65 * fused.amax(1, keepdim=True).sqrt() * unit(fused @ self.centers)
        revised = newbase[:, self.selected] / self.rms
        if hasattr(self, 'cache'):
            self.cache[i].append(revised.cpu().numpy())
        g = torch.from_numpy(transformed).to(x.device)
        r = torch.from_numpy(ranks).to(x.device)
        flags = torch.stack([torch.where(q, r >= 0.3, r >= 0.65), torch.where(q, r >= 0.5, r >= 0.82)], 1)
        # 每行按本塔组外估计计算已见覆盖，不能借用待编码池的秩
        delta = estimate(capacity.unit(cpu(x)), self.degree[i])
        supported = torch.as_tensor(delta >= 0.5, device=x.device)
        common = span = flags
        if self.pool is not None:
            # 通过原始已见类别预测和独立训练中秩获得两种读出。
            evidence = self.pool.read(combine(x, view), tokens, i, self.spectral['params'][i], predict=predict)
            if hasattr(self, 'trace'):
                self.trace[i].append(np.column_stack([evidence, cpu(a), cpu(m), delta, ranks]))
            plain = torch.from_numpy(evidence[:, 4]).to(x.device)
            wide = torch.from_numpy(evidence[:, 5]).to(x.device)

            def boundary(r):
                """统一两种角色对应的两个分界"""
                return torch.stack([torch.where(q, r >= 0.3, r >= 0.65), torch.where(q, r >= 0.5, r >= 0.82)], 1)
            common = boundary(plain)
            span = boundary(wide)
        dedicated = q | supported
        if max(scales) >= 7:
            content = g[:, self.axes]
            paired_content = revised[:, self.content_index]
        vals = self.priority(a, m)
        results = {}
        for j in scales:
            if j >= 7:
                if j == 7:
                    state = torch.as_tensor(paid[:, self.axes] >= 0, device=x.device)
                elif j == 8:
                    state = content + paired_content * self.content_sign >= 0
                elif j == 9:
                    state = (paired_content >= 0) == (self.content_sign > 0)
                else:
                    raise ValueError(j)
                bits = torch.cat([state, dedicated[:, None]], 1)
            elif j == 0:
                # 由同一单塔输入重建三种对齐的内容符号，正式推理无需另外调用其他分支
                votes = []
                for k, prior in enumerate(vals):
                    flag = (q | (prior >= 0.5)).float() * 2 - 1
                    aligned = torch.cat([target, flag[:, None]], 1)[:, self.perm[k]]
                    votes.append(g + aligned * self.sign[k] >= 0)
                proposal = votes[0]
                valid = (self.perm != self.bits - 3).all(0)
                stable = valid & (votes[1] == proposal) & (votes[2] == proposal)
                low = ~q & ~flags[:, 0] & (m < 0.5)
                first = torch.as_tensor(first_help, device=x.device)
                added = torch.as_tensor(second_help, device=x.device)
                raw = torch.as_tensor(main, device=x.device)
                # 两种辅助方向的任意凸组合均不反对该次改动
                agrees = torch.where(proposal, (first > 0) & (added > 0), (first < 0) & (added < 0))
                weak = raw.abs() < raw.abs().mean(1, keepdim=True)
                accept = low[:, None] & weak & stable & agrees
                # 保护实际改变符号的位置，原本同号的位置允许新投影决定
                frozen = accept & (proposal != (raw >= 0))
                bits = torch.where(frozen, proposal, torch.as_tensor(moved >= 0, device=x.device))
            else:
                z = (j - 1) % 3
                last = (q | (vals[z] >= 0.5)).float() * 2 - 1
                raw = torch.cat([revised, last[:, None]], 1)
                paired = raw[:, self.perm[z]]
                if j <= 3:
                    bits = g + paired * self.sign[z] >= 0
                else:
                    bits = (paired >= 0) == (self.sign[z] > 0)
            if j == 7:
                # 同时放回被覆盖位替换的轴，符号与旧先验正向对齐
                cell = torch.as_tensor(paid[:, self.removed] >= 0, device=x.device)
                if self.correlation[self.removed] < 0:
                    cell = ~cell
                bits = torch.cat([state, cell[:, None]], 1)
            tail = tail_flags(q, common, span, m, supported, vals, j)
            out = torch.cat([bits, tail], 1)
            results[j] = (2 * out.to(torch.int8) - 1).cpu()
        self.stats[i] = self.stats.get(i, torch.zeros(3, dtype=torch.long, device=x.device)) + torch.stack([q.sum(), (~q).sum(), flags.sum()])
        return results


@torch.no_grad()
def encode(models, loader, device, head, scales, queries, tokens, views, *, fixed_batch=False):
    """独立逐模态前向，不读取配对标签或另一塔特征"""
    for m in models:
        m.eval()
    out = {a: [[], []] for a in scales}
    start = 0
    for ia, ta, ig, tg, _, _ in loader:
        role = torch.arange(start, start + len(ia), device=device) < queries
        start += len(ia)
        for i, (heads, x) in enumerate(((ia, ig), (ta, tg))):
            x = x.to(device)
            h = models[i](heads.to(device), x)[0]
            segment = slice(start - len(ia), start)
            local = (tuple((v[segment] for v in views[2])) if views[2] is not None else None) if i == 0 else tokens[segment]
            values = head(h, x, i, scales, role, None if i == 0 else tokens[segment],
                          views[i][segment], local, fixed_batch=fixed_batch)
            for a, c in values.items():
                out[a][i].append(c)
    return {a: [torch.cat(parts).numpy() for parts in sides] for a, sides in out.items()}
