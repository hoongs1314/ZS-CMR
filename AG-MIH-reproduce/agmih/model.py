"""对应论文 III-B/D；未明确处的实现解释见 docs/paper_mapping.md。"""
import math

import torch
from torch import nn
from torch.nn import functional as F


class CAR(nn.Module):
    def __init__(self, visual_dim, attributes, seen_classes, cooccurrence, alpha=0.5):
        super().__init__()
        self.attributes = attributes
        self.seen_classes = seen_classes
        self.alpha = alpha
        self.fc = nn.Linear(visual_dim, attributes * seen_classes)
        self.register_buffer("cooccurrence", cooccurrence)

    def forward(self, instances):
        # 式 (1)-(3)：以式 (1) 的分数单次计算共现项，保留文中第二次 sigmoid。
        scores = self.fc(instances).unflatten(-1, (self.attributes, self.seen_classes)).sigmoid()
        scores = (scores + self.alpha * torch.einsum("ik,bmks->bmis", self.cooccurrence, scores)).sigmoid()
        return scores.amax(dim=-1)  # 式 (4)：仅在类别轴取最大值。

    def template_loss(self, category_similarity):
        # 式 (7) 未对属性 i 指定规约；这里先对每个属性求类别对之和，再取属性均值。
        weights = self.fc.weight.view(self.attributes, self.seen_classes, -1)
        normalized = F.normalize(weights, dim=-1)
        cosine = normalized @ normalized.transpose(-1, -2)
        # 原文要求 r∈(0,1)，普通余弦可为负；裁剪为显式数值解释，记录裁剪比例。
        r = cosine.clamp(1e-6, 1 - 1e-6)
        mask = ~torch.eye(self.seen_classes, device=r.device, dtype=torch.bool)
        return (category_similarity - torch.logit(r)).square()[:, mask].sum(-1).mean()

    @torch.no_grad()
    def clipped_template_fraction(self):
        weights = F.normalize(self.fc.weight.view(self.attributes, self.seen_classes, -1), dim=-1)
        cosine = weights @ weights.transpose(-1, -2)
        mask = ~torch.eye(self.seen_classes, device=cosine.device, dtype=torch.bool)
        return ((cosine[:, mask] <= 1e-6) | (cosine[:, mask] >= 1 - 1e-6)).float().mean().item()


class ATH(nn.Module):
    def __init__(self, attributes, bits, atanh_lambda=0.01, atanh_mode="inverse_square"):
        if atanh_mode not in ("inverse_square", "legacy_minus_one"):
            raise ValueError(f"未知 ATanh 模式: {atanh_mode}")
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(attributes, 256), nn.ReLU(),
                                    nn.Linear(256, 128), nn.Sigmoid(), nn.Linear(128, bits))
        self.raw_mu = nn.Parameter(torch.tensor(math.log(math.expm1(1.0))))
        self.atanh_lambda = atanh_lambda
        self.atanh_mode = atanh_mode

    @property
    def mu(self):
        return F.softplus(self.raw_mu)

    @property
    def activation_offset(self):
        # 式 (9) 是 μ 的倒数平方；减一平方仅用于读取旧实验。
        factor = self.mu.reciprocal() if self.atanh_mode == "inverse_square" else self.mu - 1
        return self.atanh_lambda * factor.square()

    def forward(self, attributes):
        return torch.tanh(self.mu * self.layers(attributes)) + self.activation_offset


class Stream(nn.Module):
    def __init__(self, cfg, cooccurrence):
        super().__init__()
        self.car = CAR(cfg["visual_dim"], cfg["attributes"], cfg["seen_classes"],
                       cooccurrence, cfg["alpha"])
        self.tta = nn.Sequential(nn.Linear(cfg["text_dim"], 1000), nn.ReLU(),
                                 nn.Linear(1000, cfg["attributes"]), nn.Sigmoid())
        self.ath = ATH(cfg["attributes"], cfg["bits"], cfg["atanh_lambda"],
                       cfg.get("atanh_mode", "inverse_square"))

    def forward(self, instances, text_vectors, base):
        attributes = self.car(instances)
        attention = attributes.softmax(dim=1)
        weighted = attention * attributes
        # Fig. 2 的 HRN 直接输入属性；基础流遵循式 (11) 的区域权重。
        image_hash = self.ath(weighted if base else attributes)
        text_attributes = self.tta(text_vectors)
        return {"attributes": attributes, "bag": weighted.sum(1) / instances.shape[1],
                "image_hash": image_hash, "text_attributes": text_attributes,
                "text_hash": self.ath(text_attributes)}


class AGMIH(nn.Module):
    def __init__(self, cfg, cooccurrence, backbone=None):
        super().__init__()
        self.cfg = cfg
        alignment_weight = float(cfg.get("refinement_alignment_weight", 0.0))
        if not math.isfinite(alignment_weight) or alignment_weight < 0:
            raise ValueError("refinement_alignment_weight 必须为有限非负数")
        self.streams = nn.ModuleList([Stream(cfg, cooccurrence) for _ in range(cfg["refinements"] + 1)])
        self.streams.apply(self._initialize)
        # 避免 Xavier 初始化覆盖已经载入的视觉骨干权重。
        self.backbone = backbone

    @staticmethod
    def _initialize(layer):
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, instances, text_vectors):
        return [stream(instances, text_vectors, base=(i == 0)) for i, stream in enumerate(self.streams)]

    def initialize_refinements(self, state=None):
        # 显式状态用于对照属性阶段与对齐阶段初始化；缺省保持原调用行为。
        if state is None:
            state = self.streams[0].state_dict()
        for stream in self.streams[1:]:
            stream.load_state_dict(state)
            # 式 (18) 没有 HRN 的文本监督项，避免把其 TTA 当作已受训练的独立分支。
            stream.tta.requires_grad_(False)


def feature_map_to_instances(feature_map):
    """[B,C,H,W] → [B,H*W,C]，保持每个位置的通道向量。"""
    return feature_map.flatten(2).transpose(1, 2)
