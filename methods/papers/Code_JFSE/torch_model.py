"""JFSE 第3.4节的 PyTorch 移植，对照保留的 train.py/run_gzsl.py。"""
import torch
from torch import nn
from torch.nn import functional as F


class Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        ctx.weight = weight
        return x.view_as(x)

    @staticmethod
    def backward(ctx, gradient):
        return -ctx.weight * gradient, None


def mlp(dims, activation=None, last=False):
    layers = []
    for i, (a, b) in enumerate(zip(dims, dims[1:])):
        linear = nn.Linear(a, b)
        # tf-slim fully_connected 默认 Xavier uniform、零 bias。
        nn.init.xavier_uniform_(linear.weight)
        nn.init.zeros_(linear.bias)
        layers.append(linear)
        if activation and (last or i < len(dims) - 2):
            layers.append(activation())
    return nn.Sequential(*layers)


def cmpm(image, text, labels):
    # 原实现保持完整多标签向量相等才构成正对；不换成任意标签重叠。
    match = (labels[:, None] == labels[None]).all(-1).to(image.dtype)
    match = match / match.sum(1, keepdim=True)
    normalize = lambda x: x / x.square().sum(-1, keepdim=True).clamp_min(1e-12).sqrt()
    a = (image @ normalize(text).T).softmax(-1)
    b = (text @ normalize(image).T).softmax(-1)
    return sum((v * (1e-8 + v / (match + 1e-8)).log()).sum(1).mean() for v in (a, b))


class JFSE(nn.Module):
    def __init__(self, dimension=512, noise=300, hidden=4096):
        super().__init__()
        self.dimension, self.noise, self.hidden = dimension, noise, hidden
        self.generators = nn.ModuleList([mlp([dimension + noise, hidden, dimension], nn.ReLU, True) for _ in range(2)])
        self.discriminators = nn.ModuleList([mlp([dimension * 2, hidden, 1], lambda: nn.LeakyReLU(.2)) for _ in range(2)])
        self.regressors = nn.ModuleList([mlp([dimension, hidden, dimension], nn.ReLU, True) for _ in range(2)])
        # 作者 domain classifier 三层均为线性，150/75 宽度不随输入维度改变。
        self.domain = mlp([dimension, 150, 75, 2])

    def encode(self, x, modality):
        return self.regressors[0 if modality == 'image' else 1](x)

    def discriminator_loss(self, real, attrs, noise):
        loss = 0.
        for g, d, x, z in zip(self.generators, self.discriminators, real, noise):
            fake = g(torch.cat((attrs, z), 1)).detach()
            alpha = torch.rand(len(x), 1, device=x.device, dtype=x.dtype)
            middle = (alpha * x + (1 - alpha) * fake).requires_grad_(True)
            score = d(torch.cat((middle, attrs), 1))
            grad = torch.autograd.grad(score.sum(), middle, create_graph=True)[0]
            penalty = 10 * (grad.norm(dim=1) - 1).square().mean()
            loss = loss + d(torch.cat((fake, attrs), 1)).mean() - d(torch.cat((x, attrs), 1)).mean() + penalty
        return loss

    def objectives(self, real, attrs, labels, noise, unseen_attrs, unseen_labels, unseen_noise, reversal, beta, gamma, cycle):
        generated = [g(torch.cat((attrs, z), 1)) for g, z in zip(self.generators, noise)]
        unseen = [g(torch.cat((unseen_attrs, z), 1)) for g, z in zip(self.generators, unseen_noise)]
        original = [r(x) for r, x in zip(self.regressors, real)]
        synthetic = [r(x) for r, x in zip(self.regressors, generated)]
        novel = [r(x) for r, x in zip(self.regressors, unseen)]
        def adv(pair):
            return sum(F.cross_entropy(self.domain(Reverse.apply(x, reversal)), torch.full((len(x),), 1 - i, device=x.device, dtype=torch.long)) for i, x in enumerate(pair))
        def reconstruction(pair, target):
            return sum(F.mse_loss(x, target) for x in pair)
        parts = dict(da_seen=cmpm(*original, labels) + cmpm(*synthetic, labels), da_unseen=cmpm(*novel, unseen_labels),
                     adv_seen=adv(original) + adv(synthetic), adv_unseen=adv(novel),
                     cyc_seen=reconstruction(original, attrs) + reconstruction(synthetic, attrs), cyc_unseen=reconstruction(novel, unseen_attrs))
        for key in ('da', 'adv', 'cyc'):
            parts[key + '_zero'] = parts[key + '_seen'] + parts[key + '_unseen']
        alignment = beta * parts['da_zero'] + gamma * parts['adv_zero'] + cycle * parts['cyc_zero']
        gan = -sum(d(torch.cat((x, attrs), 1)).mean() for d, x in zip(self.discriminators, generated))
        return dict(generator=gan + alignment, regressor=alignment, domain=gamma * parts['adv_zero']), parts

    def optimizers(self):
        return {name: torch.optim.Adam(module.parameters(), lr=1e-4, betas=(.5, .999), eps=1e-8)
                for name, module in (('discriminator', self.discriminators), ('generator', self.generators), ('regressor', self.regressors), ('domain', self.domain))}

    def step(self, batch, optimizers):
        # 每次更新后重算计算图，保留固定三折入口的 5D -> G -> R -> M 顺序。
        modules = dict(discriminator=self.discriminators, generator=self.generators, regressor=self.regressors, domain=self.domain)
        records = {}
        for name in ('discriminator',) * 5 + ('generator', 'regressor', 'domain'):
            for key, module in modules.items():
                module.requires_grad_(key == name)
            optimizers[name].zero_grad(set_to_none=True)
            if name == 'discriminator':
                loss = self.discriminator_loss(batch['real'], batch['attrs'], batch['noise'])
            else:
                losses, parts = self.objectives(**batch)
                loss = losses[name]
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite JFSE ' + name + ' loss')
            loss.backward()
            if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in modules[name].parameters()):
                raise FloatingPointError('Missing/nonfinite JFSE ' + name + ' gradient')
            optimizers[name].step()
            records[name] = float(loss.detach())
        self.requires_grad_(True)
        return records, {k: float(v.detach()) for k, v in parts.items()}
