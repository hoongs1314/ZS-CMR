"""冻结两侧 CLIP，在每塔最后三个 Transformer 块之后加入零输出残差。"""
from pathlib import Path

import torch
from torch import nn

from methods.ours.PuXIMH.model import PuXIMH


class AdaptedBlock(nn.Module):
    def __init__(self, block, width, bottleneck=64):
        super().__init__()
        self.block = block
        self.down = nn.Linear(width, bottleneck)
        self.up = nn.Linear(bottleneck, width)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        x = self.block(x)
        return x + self.up(torch.nn.functional.gelu(self.down(x)))


class FrozenCLIPAdapter(PuXIMH):
    paired_only = True

    def __init__(self, weights, classes, device):
        super().__init__(weights, classes, device)
        self.student.requires_grad_(False)
        # 适配器初始化不消耗后续训练及增强的随机序列。
        with torch.random.fork_rng(devices=[]):
            for blocks in self._towers():
                for i in range(len(blocks) - 3, len(blocks)):
                    block = blocks[i]
                    blocks[i] = AdaptedBlock(block, block.attn.embed_dim)

    def _towers(self):
        return self.student.visual.transformer.resblocks, self.student.transformer.resblocks

    def train(self, mode=True):
        super().train(mode)
        self.student.eval()
        for blocks in self._towers():
            for block in list(blocks)[-3:]:
                block.down.train(mode)
                block.up.train(mode)
        return self

    def optimizer(self):
        return torch.optim.Adam((p for p in self.parameters() if p.requires_grad),
                                lr=1e-4, weight_decay=.001)

    def verify_step(self, joint):
        """在 backward 后、step 前调用；全零 up 使第一步 down 梯度为零。"""
        required = {"local_projection": self.text_to_patch.weight, "local_match": self.match.weight,
                    "local_decoder": self.decoder.layers[-1].linear2.weight}
        adapter_ids = set()
        for tower, blocks in zip(("image", "text"), self._towers()):
            for i, block in enumerate(list(blocks)[-3:]):
                for layer in (block.down, block.up):
                    adapter_ids.update(id(p) for p in layer.parameters())
                required[f"{tower}_{i}_up"] = block.up.weight
                if torch.count_nonzero(block.up.weight.detach()):
                    required[f"{tower}_{i}_down"] = block.down.weight

        frozen = list(self.teacher.parameters()) + [
            p for p in self.student.parameters() if id(p) not in adapter_ids]
        if any(p.requires_grad or p.grad is not None for p in frozen):
            raise RuntimeError("冻结的图文塔或教师参数参与了更新")
        if joint:
            for bits, head in self.heads.items():
                required["rotation_" + bits] = head.rotation
                required["books_" + bits] = head.books
        for name, p in required.items():
            if p.grad is None or not torch.isfinite(p.grad).all() or not p.grad.abs().any():
                raise FloatingPointError("缺失、非有限或全零梯度: " + name)


def build_adapter(variant, weights, classes, device):
    if variant == "siglip_adapter":
        from .siglip_adapter import build_siglip_adapter
        return build_siglip_adapter(weights, classes, device)
    if variant != "adapter":
        raise ValueError(f"未知 CLIP adapter 变体: {variant}")
    if not Path(weights).is_file():
        raise FileNotFoundError(weights)
    return FrozenCLIPAdapter(weights, classes, device).to(device)
