"""MSIH 基线的单模态分支与训练前的 D³ 选头。"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class HashBranch(nn.Module):
    """图像和文本各建一个分支，结构相同，参数独立。"""

    def __init__(self, head_ids, bits):
        """初始化选中头的权重和两个投影网络"""
        super().__init__()
        # 头编号固定，只有这些头之间的相对权重参与学习
        self.register_buffer("head_ids", head_ids)
        self.mask = nn.Parameter(torch.ones(len(head_ids)))
        self.hash = nn.Sequential(
            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Linear(1024, bits),
        )
        self.restore = nn.Sequential(
            nn.Linear(bits, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
        )

    def forward(self, heads, alpha, mixed_heads=None):
        """将多头特征压成连续哈希码并重构全局特征"""
        # heads 为 [B, 144, 512] 或 [B, 96, 512]，选头后为 [B, K, 512]
        selected = F.normalize(heads[:, self.head_ids], dim=-1)
        if mixed_heads is not None:
            mixed = F.normalize(mixed_heads[:, self.head_ids], dim=-1)
            # 同一批样本共用保留位置，各模态独立抽取，约 20% 的头保留原值
            keep = (torch.rand(len(self.head_ids)) < 0.2).to(heads.device)
            augmented = torch.where(keep[None, :, None], selected, mixed)
            selected = torch.cat([selected, augmented], dim=0)

        # 每个头有一个可学习的分数，沿头维加权求和得到 512 维向量
        weights = self.mask.softmax(dim=0)
        pooled = (selected * weights[None, :, None]).sum(dim=1)
        code = torch.tanh(alpha * self.hash(pooled))
        return code, self.restore(code)

    @torch.no_grad()
    def sparsify_mask(self):
        """将排名靠后的软掩码分数置零"""
        # 置零后仍参与下一次 softmax，D³ 选出的头编号保持不变
        order = self.mask.argsort(descending=True)
        self.mask[order[len(order) // 2:]] = 0


def head_score(points, kmeans):
    """根据簇间距离、簇内距离和整体离散度给一个头打分"""
    result = kmeans(points.unsqueeze(0))
    centers, labels = result.centers[0], result.labels[0]
    # 先在每个非空簇内求平均，再让各簇等权参与计算
    distances = []
    for index, center in enumerate(centers):
        members = points[labels == index]
        if len(members):
            distances.append((members - center).norm(dim=1).mean())
    intra = torch.stack(distances).mean()
    inter = torch.pdist(centers).mean()
    spread = (points - points.mean(dim=0)).norm(dim=1).mean()
    return inter / (intra + 1e-8) * spread


@torch.no_grad()
def select_heads(heads, clusters, ratio, device):
    """用本折训练样本执行一次 D³ 硬选头"""
    from torch_kmeans import KMeans

    kmeans = KMeans(n_clusters=clusters, seed=42, verbose=False)
    # 图文使用相同的五组样本，每组对所有头分别聚类
    rows = np.random.RandomState(2024).permutation(len(heads))
    scores = []
    for group in np.array_split(rows, 5):
        batch = heads[group].to(device)
        scores.append(torch.stack([head_score(points.contiguous(), kmeans) for points in batch.unbind(1)]))
    scores = torch.stack(scores).cpu()

    # 同时进入五组得分前列和组间方差前列的头才保留，原版按方差降序
    variance = scores.var(dim=0, unbiased=False, keepdim=True)
    ranks = torch.cat([scores, variance]).argsort(dim=1, descending=True)
    count = int(heads.size(1) * ratio)
    votes = torch.bincount(ranks[:, :count].flatten(), minlength=heads.size(1))
    head_ids = torch.where(votes == len(ranks))[0]
    if not len(head_ids):
        raise ValueError("D³ 没有选中任何头，请核对特征和选头比例")
    return head_ids
