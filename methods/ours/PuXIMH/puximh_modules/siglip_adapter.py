"""固定分辨率 SigLIP2 B/16 学生与固定 CLIP 教师的配对监督对照。"""
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from methods.ours.PuXIMH.model import LOSS_WEIGHTS, PuXIMH, paired_rank
from tools.experiments.depro_puxim.data import MEAN, STD
from .adapters import AdaptedBlock, FrozenCLIPAdapter


class AdaptedSiglipBlock(AdaptedBlock):
    def forward(self, *args, **kwargs):
        result = self.block(*args, **kwargs)
        # 4.40 返回 (hidden_state, [attention])，新版接口可直接返回 Tensor。
        x = result[0] if isinstance(result, tuple) else result
        x = x + self.up(F.gelu(self.down(x)))
        return (x, *result[1:]) if isinstance(result, tuple) else x


def load_siglip(snapshot):
    from transformers import SiglipModel
    from .siglip_tokenizer import load_tokenizer

    tokenizer = load_tokenizer(Path(snapshot))
    student, info = SiglipModel.from_pretrained(
        snapshot, local_files_only=True, use_safetensors=True, output_loading_info=True)
    if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError(f"SigLIP2 权重与本机实现不匹配: {info}")
    return student, tokenizer


class SiglipAdapter(FrozenCLIPAdapter):
    def __init__(self, weights, classes, device, snapshot):
        # 沿用原配对模型教师、原型、decoder 初值与五个原版量化头。
        PuXIMH.__init__(self, weights, classes, device)
        del self.student
        with torch.random.fork_rng(devices=[]):
            self.student, self.tokenizer = load_siglip(snapshot)
            v, t = self.student.config.vision_config, self.student.config.text_config
            if (v.image_size, v.patch_size, v.hidden_size, t.hidden_size,
                v.num_hidden_layers, t.num_hidden_layers, t.max_position_embeddings) != (
                    224, 16, 768, 768, 12, 12, 64):
                raise ValueError("需要 SigLIP2 Base Patch16 固定 224 权重")
            self.student.requires_grad_(False)
            for blocks in self._towers():
                for i in range(len(blocks) - 3, len(blocks)):
                    blocks[i] = AdaptedSiglipBlock(blocks[i], 768)
            self.text_to_patch = nn.Linear(768, 768)
            for head in self.heads.values():
                # 使用原生768维余弦空间，仅使训练集拟合的PCA接受768维。
                head.mean = torch.zeros(768)
                head.pca = torch.zeros(768, head.bits)
        self.register_buffer("clip_input_mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("clip_input_std", torch.tensor(STD).view(1, 3, 1, 1))

    def _towers(self):
        return self.student.vision_model.encoder.layers, self.student.text_model.encoder.layers

    def tokenize(self, texts, truncate=True):
        texts = [texts] if isinstance(texts, str) else texts
        ids = self.tokenizer([s.lower() for s in texts], padding="max_length", max_length=64,
                             truncation=truncate, return_attention_mask=False, return_tensors="pt").input_ids
        return ids

    def image_tokens(self, image, layers=False):
        # 保留共同数据增强/裁剪，只将同一批样本从 CLIP 归一化换到 [-1,1]。
        pixels = (image * self.clip_input_std + self.clip_input_mean - .5) * 2
        tower = self.student.vision_model
        if not layers:
            return tower(pixel_values=pixels, return_dict=True).pooler_output, []
        # 196 个 raster-order patch 全保留，SigLIP 无 CLS。逐层读取使局部重建和全局池化共享一次前向。
        x = tower.embeddings(pixels)
        local = []
        for i, block in enumerate(tower.encoder.layers):
            result = block(x, attention_mask=None)
            x = result[0] if isinstance(result, tuple) else result
            if i >= len(tower.encoder.layers) - 3:
                local.append(tower.post_layernorm(x))
        return tower.head(local[-1]), local

    def text_tokens(self, tokens):
        # 官方 tokenizer model_input_names 仅有 input_ids；按原生塔对最后一个位置池化。
        # 右补齐位置仅在下游局部 decoder 中屏蔽，原生 SigLIP 文本塔保留其预训练输入形式。
        r = self.student.text_model(input_ids=tokens, return_dict=True)
        return r.pooler_output, r.last_hidden_state, tokens.eq(self.tokenizer.pad_token_id)

    def encode(self, value, modality):
        if modality == "image":
            v = self.image_tokens(value)[0]
        elif modality == "text":
            v = self.text_tokens(value)[0]
        else:
            raise ValueError(modality)
        return F.normalize(v, dim=-1)

    def loss(self, image, tokens, labels, rows, joint=True):
        iv, layers = self.image_tokens(image, layers=True)
        tv, text, padding = self.text_tokens(tokens)
        targets = self.purified_targets(image, labels)
        neg = torch.multinomial((labels @ labels.T == 0).float(), 1).flatten()
        tri = F.triplet_margin_loss(tv, iv, iv[neg], margin=2)
        rec = sum(F.mse_loss(layer.float(), target.float()) for layer, target in zip(layers, targets))
        order = torch.randperm(text.size(1), device=text.device)
        query = self.text_to_patch(text)[:, order].repeat(2, 1, 1)
        mask = padding[:, order].repeat(2, 1)
        memory = targets[-1][:, torch.randperm(targets[-1].size(1), device=text.device)]
        decoded = self.decoder(query, torch.cat((memory, memory[neg])), tgt_key_padding_mask=mask)
        pooled = decoded.masked_fill(mask.unsqueeze(-1), 0).sum(1) / (~mask).sum(1, keepdim=True)
        truth = torch.arange(len(decoded), device=text.device).lt(len(iv)).long()
        terms = dict(triplet=tri, reconstruction=rec, interaction=F.cross_entropy(self.match(pooled), truth))
        with torch.autocast(iv.device.type, enabled=False):
            if joint:
                features = torch.cat((iv, tv))
                losses = {name: [] for name in ("adc", "hamming", "vertex", "pq_mse")}
                for head in self.heads.values():
                    z = head(features)
                    q = head.quantize(z)
                    _, zt = z.chunk(2)
                    qi, _ = q.chunk(2)
                    bi, bt = head.binary(z).chunk(2)
                    t2i = -torch.cdist(zt, qi).square() / head.bits
                    ham = (bi @ bt.T) / head.bits
                    losses["adc"].append(paired_rank(t2i, neg))
                    losses["hamming"].append(paired_rank(ham.T, neg))
                    losses["vertex"].append((z.abs() - 1).square().mean())
                    losses["pq_mse"].append(F.mse_loss(q, z))
                terms.update({k: torch.stack(v).mean() for k, v in losses.items()})
            loss = sum(LOSS_WEIGHTS[k] * v for k, v in terms.items())
        return loss, {k: v.detach() for k, v in terms.items()}


def build_siglip_adapter(weights, classes, device):
    if not Path(weights).is_file():
        raise FileNotFoundError(weights)
    snapshot = Path(os.environ["PUXIMH_SIGLIP2_DIR"])
    for item in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"):
        if not (snapshot / item).is_file():
            raise FileNotFoundError(snapshot / item)
    return SiglipAdapter(weights, classes, device, snapshot).to(device)
