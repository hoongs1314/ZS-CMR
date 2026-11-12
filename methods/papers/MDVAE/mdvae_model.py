"""MDVAE 论文 Eq.(4)-(9) 的适配实现；参考源码原样保留在同目录。

编码器宽度来自参考仓库；三层解码器及跨模态输出头按论文 p.964 补齐。
输入为冻结 CLIP 全局特征，输出仅取 invariant 分布均值。
"""
import torch
from torch import nn
from torch.nn import functional as F


def mlp(dims):
    layers = []
    for i, (a, b) in enumerate(zip(dims, dims[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(dims) - 2:
            layers.extend([nn.BatchNorm1d(b, momentum=0.9), nn.LeakyReLU(0.2)])
    return nn.Sequential(*layers)


class Encoder(nn.Module):
    def __init__(self, dim, latent):
        super().__init__()
        self.net = mlp([dim, 512, 256, 2 * latent])

    def forward(self, x):
        mean, logvar = self.net(x).chunk(2, dim=1)
        return mean, logvar


class Decoder(nn.Module):
    def __init__(self, latent, specific, own_dim, other_dim):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(latent + specific, 128),
                                  nn.BatchNorm1d(128, momentum=0.9), nn.LeakyReLU(0.2),
                                  nn.Linear(128, 128), nn.BatchNorm1d(128, momentum=0.9),
                                  nn.LeakyReLU(0.2))
        self.own = nn.Linear(128, own_dim)
        self.cross = nn.Linear(128, other_dim)

    def forward(self, h, z, cross=False):
        v = self.body(torch.cat([h, z], dim=1))
        return self.cross(v) if cross else self.own(v)


def sample(dist):
    mean, logvar = dist
    return mean + torch.exp(0.5 * logvar) * torch.randn_like(mean)


def kl(q, p=None):
    """对角高斯 KL；每样本潜在维求和，再在 batch 上平均。"""
    m, lv = q
    if p is None:
        values = lv.exp() + m.square() - 1 - lv
    else:
        pm, plv = p
        values = plv - lv + (lv.exp() + (m-pm).square()) / plv.exp() - 1
    return 0.5 * values.sum(1).mean()


class MDVAE(nn.Module):
    def __init__(self, classes, input_dims=(512, 512), latent=64, specific=64,
                 alpha=0.001, beta=0.01, gamma=10.0, lambda_cls=0.01):
        super().__init__()
        x, y = input_dims
        self.specific_image = Encoder(x, specific)
        self.specific_text = Encoder(y, specific)
        self.invariant_image = Encoder(x, latent)
        self.invariant_text = Encoder(y, latent)
        self.decode_image = Decoder(latent, specific, x, y)
        self.decode_text = Decoder(latent, specific, y, x)
        self.semantic = mlp([x+y, 1024, 512, 1024])
        self.classifier = nn.Linear(1024, classes)
        self.prior = mlp([1024, 512, 256, latent*2])
        self.fusion_decoder = mlp([latent, 512, 512, x+y])
        self.weights = dict(alpha=alpha, beta=beta, gamma=gamma, lambda_cls=lambda_cls)

    def encode_image(self, x):
        return self.invariant_image(x)[0]

    def encode_text(self, y):
        return self.invariant_text(y)[0]

    def forward(self, x, y, target):
        qx, qy = self.specific_image(x), self.specific_text(y)
        hx, hy = self.invariant_image(x), self.invariant_text(y)
        xy = torch.cat([x, y], dim=1)
        semantic = self.semantic(xy)
        prior = self.prior(semantic).chunk(2, dim=1)
        zx, zy, sx, sy = sample(qx), sample(qy), sample(hx), sample(hy)
        # CICR 交换 invariant 分量，使用原模态 decoder 的跨模态头重构另一模态。
        losses = dict(
            intra=F.mse_loss(self.decode_image(sx, zx), x) + F.mse_loss(self.decode_text(sy, zy), y),
            cicr=F.mse_loss(self.decode_image(sy, zx, True), y) + F.mse_loss(self.decode_text(sx, zy, True), x),
            fusion=F.mse_loss(self.fusion_decoder(sample(prior)), xy),
            alignment=kl(hx, prior) + kl(hy, prior),
            specific=kl(qx) + kl(qy),
            classification=F.cross_entropy(self.classifier(semantic), target))
        w = self.weights
        losses['total'] = (losses['intra'] + losses['fusion'] + w['alpha']*losses['alignment']
                           + w['beta']*losses['specific'] + w['gamma']*losses['cicr']
                           + w['lambda_cls']*losses['classification'])
        return losses
