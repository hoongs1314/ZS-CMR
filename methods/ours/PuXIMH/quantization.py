"""训练集校准的共享 PCA、正交旋转、二值码和可训练乘积码本。"""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from tools.experiments.posthoc.itq import ITQHash

BITS = (8, 16, 32, 64, 128)
ITQ_STEPS = 10
KMEANS_STEPS = 10


def initial_books(z, seed):
    """以训练向量初始化每个八维子空间的 256 个中心，空簇取当前误差最大的样本。"""
    blocks = z.detach().cpu().reshape(len(z), -1, 8)
    if len(blocks) < 256:
        raise ValueError("PQ 初始化至少需要 256 个训练向量")
    rng = torch.Generator().manual_seed(seed)
    books = []
    for block in blocks.unbind(1):
        samples = block.contiguous()
        centers = samples[torch.randperm(len(samples), generator=rng)[:256]].clone()
        for _ in range(KMEANS_STEPS):
            errors, indices = torch.cdist(samples, centers).min(1)
            counts = torch.bincount(indices, minlength=256)
            sums = torch.zeros_like(centers).index_add_(0, indices, samples)
            centers = sums / counts.clamp_min(1)[:, None]
            empty = counts == 0
            if empty.any():
                centers[empty] = samples[errors.topk(int(empty.sum())).indices]
        books.append(centers)
    return torch.stack(books)


class DeepITQPQ(nn.Module):
    def __init__(self, bits):
        super().__init__()
        self.bits = bits
        self.register_buffer("mean", torch.zeros(512))
        self.register_buffer("pca", torch.zeros(512, bits))
        self.register_buffer("initial_rotation", torch.eye(bits))
        self.register_buffer("scale", torch.ones(()))
        self.register_buffer("eye", torch.eye(bits), persistent=False)
        self.rotation = nn.Parameter(torch.zeros(bits, bits))
        self.books = nn.Parameter(torch.zeros(bits // 8, 256, 8))

    @torch.no_grad()
    def calibrate(self, image, text, seed):
        # 调用方仅传当前训练名单；图文向量已经分别做 L2 归一化且按同一行号排列。
        init = ITQHash(self.bits, iterations=ITQ_STEPS, seed=seed).fit(image, text)
        self.mean.copy_(torch.from_numpy(init.mean))
        self.pca.copy_(torch.from_numpy(init.pc))
        self.initial_rotation.copy_(torch.from_numpy(init.rotation))
        self.rotation.zero_()
        self.scale.fill_(1)
        vectors = torch.from_numpy(np.concatenate((image, text))).to(self.mean.device)
        z = self(vectors)
        # 各码长只用一个训练集尺度，保留子空间几何，并让 ±1 目标有一致的量级。
        self.scale.copy_(z.square().mean().rsqrt())
        self.books.copy_(initial_books(z * self.scale, seed))
        if not torch.isfinite(self.books).all():
            raise FloatingPointError("量化初始化出现非有限值")
        return {"training_vectors": len(vectors), "pca_rank": init.history["active_rank"],
                "scale": self.scale.item()}

    def forward(self, features):
        with torch.autocast(features.device.type, enabled=False):
            skew = self.rotation - self.rotation.T
            update = torch.linalg.solve(self.eye - skew, self.eye + skew)
            basis = self.pca @ (self.initial_rotation @ update)
            return ((F.normalize(features.float()) - self.mean) @ basis) * self.scale

    @staticmethod
    def binary(z):
        # 零归入 +1。前向精确输出二值码，反向使用 tanh 的导数。
        hard = torch.where(z >= 0, 1., -1.)
        soft = z.tanh()
        return hard + (soft - soft.detach())

    def quantize(self, z):
        blocks = z.reshape(len(z), -1, 8)
        dist = (blocks[:, :, None, :] - self.books).square().sum(-1)
        soft = (-dist / 2).softmax(-1)
        hard = F.one_hot(dist.argmin(-1), 256).to(soft)
        assignment = hard + (soft - soft.detach())
        return torch.einsum("bmk,mkd->bmd", assignment, self.books).flatten(1)


def rank(scores, overlap, same):
    """原配对与其他共享标签正例使用不同间隔，每个有语义正例的查询等权。"""
    hardest = scores.masked_fill(overlap, -torch.inf).amax(1)
    paired = F.relu(0.2 + hardest - scores.diag()).mean()
    partial = overlap & ~same
    count = partial.sum(1)
    penalty = F.relu(0.1 + hardest[:, None] - scores)
    per_anchor = (penalty * partial).sum(1) / count.clamp_min(1)
    return paired + per_anchor.sum() / (count > 0).sum().clamp_min(1)


def bidirectional_rank(i2t, t2i, overlap, same):
    return (rank(i2t, overlap, same) + rank(t2i, overlap, same)) / 2
