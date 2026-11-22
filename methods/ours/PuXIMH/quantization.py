"""图文共享的深度 ITQ 旋转和可训练乘积码本。"""
import torch
from torch import nn
import torch.nn.functional as F

BITS = (8, 16, 32, 64, 128)


class DeepITQPQ(nn.Module):
    def __init__(self, bits):
        super().__init__()
        self.project = nn.Linear(512, bits)
        nn.init.orthogonal_(self.project.weight)
        nn.init.zeros_(self.project.bias)
        self.rotation = nn.Parameter(torch.zeros(bits, bits))
        self.register_buffer("eye", torch.eye(bits))
        self.books = nn.Parameter(torch.randn(bits // 8, 256, 8) * 0.7)

    def forward(self, features):
        # Cayley 变换保持正交，量化距离与线性求解均使用 float32。
        with torch.autocast(features.device.type, enabled=False):
            skew = self.rotation - self.rotation.T
            rotation = torch.linalg.solve(self.eye - skew, self.eye + skew)
            return self.project(F.normalize(features.float())) @ rotation * (512 ** 0.5)

    def quantize(self, z):
        blocks = z.reshape(len(z), -1, 8)
        dist = (blocks[:, :, None] - self.books).square().sum(-1)
        soft = (-dist / 2).softmax(-1)
        hard = F.one_hot(dist.argmin(-1), 256).to(soft)
        assignment = hard + (soft - soft.detach())
        return torch.einsum("bmk,mkd->bmd", assignment, self.books).flatten(1)


def rank(scores, overlap, same):
    # 原配对始终受监督。不同样本共享标签时，约束其得分高于最难无交集负例。
    worst_neg = scores.masked_fill(overlap, -torch.inf).amax(1)
    paired = F.relu(0.2 + worst_neg - scores.diag()).mean()
    partial = overlap & ~same
    penalties = F.relu(0.1 + worst_neg[:, None] - scores)
    return paired + (penalties * partial).sum() / partial.sum().clamp_min(1)
