"""将 CSD 的双向分布匹配加到原版 MSIH 的单个层级"""
from types import SimpleNamespace
from torch.nn import functional as F
import torch
from methods.papers.CSD.metric import Loss, cs_divergence


def probability(a, b):
    """复用作者余弦分布的温度与行归一化"""
    return Loss.compute_similarity_matrix(SimpleNamespace(epsilon=1e-08), a, b, 0.1)


def pair(a, b, target):
    """按论文公式 7 和 9 实现双模态 CS 散度"""
    ref = F.normalize(target, p=1, dim=1)
    return -F.cosine_similarity(probability(a, b), ref, dim=1).log().mean()


class Auxiliary:

    def __init__(self, arm, source, rows, cfg, inner):
        """只读取当前训练阶段允许的标签列"""
        if arm not in ('CSHash', 'CSRestore', 'CSJoint'):
            raise ValueError(arm)
        self.arm = arm
        cols = source.split['inner_seen_columns' if inner else 'seen_columns']
        self.y = torch.as_tensor(source.labels[rows][:, cols].copy(), device=cfg.device, dtype=torch.float32)
        assert self.y.any(1).all()

    def objective(self, ih, th, ir, tx, index, ig, tg):
        """分别匹配原始哈希 重构向量或含冻结参考的三组分布"""
        n = len(index)
        y = self.y[index.to(ih.device)]
        target = (y @ y.T > 0).float()
        a, b = (ih[:n], th[:n]) if self.arm == 'CSHash' else (ir[:n], tx[:n])
        if self.arm != 'CSJoint':
            return pair(a, b, target) + pair(b, a, target)
        # 第三视图为当前训练样本的冻结图文均值 不额外引入音频或测试侧数据
        z = F.normalize(ig, dim=1) + F.normalize(tg, dim=1)
        return (
            cs_divergence(probability(b, z), probability(b, a), probability(z, a), target)
            + cs_divergence(probability(z, b), probability(a, b), probability(a, z), target)
        )

    def step(self, trainer, models, opts, inputs, index):
        """计算一次原损失与指定分支的训练增量"""
        ia, ta, ig, tg = inputs
        cfg = trainer.args
        im, tm, igm, tgm, _ = trainer.mixup_data(*inputs)
        ih, ir, *_ = models[0](ia, ig, im)
        th, tx, *_ = models[1](ta, tg, tm)
        entropy = ih.new_zeros(())
        for m in models:
            for parameter in m.mask.parameters():
                if parameter.requires_grad:
                    p = parameter.flatten().softmax(0)
                    entropy -= (p * (p + 1e-10).log()).sum()
        target_i, target_t = (torch.cat([ig, igm]), torch.cat([tg, tgm]))
        base = (
            trainer.contrastiveLoss(ih, th, cfg.TEMPERATURE)
            + cfg.lambda1 * trainer.contrastiveLoss(ir, tx, cfg.TEMPERATURE)
            + cfg.lambda2 * (F.mse_loss(ir, target_i) + F.mse_loss(tx, target_t))
            + cfg.lambda3 * (F.mse_loss(ir, target_t) + F.mse_loss(tx, target_i))
            + cfg.a1 * entropy
        )
        extra = self.objective(ih, th, ir, tx, index, ig, tg)
        loss = base + extra
        assert torch.isfinite(loss)
        if not hasattr(self, 'checked'):
            original = models[1].hash[0].weight.detach().clone()
            g = torch.autograd.grad(extra, th, retain_graph=True)[0]
            assert g.abs().max() > 0 and torch.isfinite(g).all()
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        loss.backward()
        if not hasattr(self, 'checked'):
            grads = [m.hash[0].weight.grad for m in models]
            assert grads and all((torch.isfinite(g).all() for g in grads)) and any((g.abs().max() > 0 for g in grads))
            self.checked = True
        for opt in opts:
            opt.step()
        if not hasattr(self, 'updated'):
            assert not torch.equal(original, models[1].hash[0].weight)
            self.updated = True
        return dict(total=loss.item(), extra=extra.item(), original=base.item())
