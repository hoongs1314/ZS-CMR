import torch
import torch.nn.functional as F
from torch import nn

from methods.papers.PuXIM.model_ml import PuXIMML, visual_tokens
from .quantization import BITS, DeepITQPQ, rank


class PuXIMH(PuXIMML):
    def __init__(self, weights, classes, device):
        super().__init__(weights, classes, device)
        self.heads = nn.ModuleDict({str(b): DeepITQPQ(b) for b in BITS})

    def optimizer(self):
        new = [p for n, p in self.named_parameters() if p.requires_grad and not n.startswith("student.")]
        return torch.optim.Adam([
            {"params": self.student.parameters(), "lr": 1e-5},
            {"params": new, "lr": 1e-4},
        ], weight_decay=0.001)

    def loss(self, image, tokens, labels, rows):
        iv, layers = visual_tokens(self.student, image, True)
        tv, text, padding = self.text_tokens(tokens)
        targets = self.purified_targets(image, labels)
        overlap = labels @ labels.T > 0
        same = rows[:, None] == rows
        neg = torch.multinomial((~overlap).float(), 1).flatten()
        tri = (F.triplet_margin_loss(tv, iv, iv[neg], margin=2)
               + F.triplet_margin_loss(iv, tv, tv[neg], margin=2)) / 2
        rec = sum(F.mse_loss(layer[:, 1:].float(), target.float())
                  for layer, target in zip(layers, targets))
        order = torch.randperm(text.size(1), device=text.device)
        query = self.text_to_patch(text)[:, order].repeat(2, 1, 1)
        mask = padding[:, order].repeat(2, 1)
        memory = targets[-1][:, torch.randperm(targets[-1].size(1), device=text.device)]
        decoded = self.decoder(query, torch.cat((memory, memory[neg])), tgt_key_padding_mask=mask)
        pooled = decoded.masked_fill(mask.unsqueeze(-1), 0).sum(1) / (~mask).sum(1, keepdim=True)
        truth = torch.arange(len(decoded), device=text.device).lt(len(iv)).long()
        inter = F.cross_entropy(self.match(pooled), truth)
        with torch.autocast(iv.device.type, enabled=False):
            sim = F.normalize(iv.float()) @ F.normalize(tv.float()).T
            semantic = (rank(sim, overlap, same) + rank(sim.T, overlap, same)) / 2
            quant = []
            for head in self.heads.values():
                z = head(torch.cat((iv, tv)))
                q = head.quantize(z)
                zi, zt = z.chunk(2)
                qi, qt = q.chunk(2)
                # 训练中使用硬索引对应的重建向量，两个方向分别模拟正式 ADC。
                i2t = -torch.cdist(zi, qt).square() / z.size(1)
                t2i = -torch.cdist(zt, qi).square() / z.size(1)
                adc = (rank(i2t, overlap, same) + rank(t2i, overlap, same)) / 2
                quant.append(adc + 0.05 * (z.abs() - 1).square().mean()
                             + 0.1 * F.mse_loss(q, z))
        return tri + 0.05 * rec + 0.1 * inter + semantic + torch.stack(quant).mean()
