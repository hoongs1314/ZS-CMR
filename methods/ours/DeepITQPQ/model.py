"""配对监督的图文编码器与端到端深度 ITQ-PQ。"""
import torch
import torch.nn.functional as F
from torch import nn

from .backbone import PairedBackbone, visual_tokens
from .quantization import BITS, DeepITQPQ

# 量化项先对五个码长取均值。ADC 为主检索，汉明排序为辅助监督。
LOSS_WEIGHTS = dict(triplet=1., reconstruction=.05, interaction=.1,
                    adc=1., hamming=.25, vertex=.05, pq_mse=.1)


BASELINE = "PuXIM-ML-hash-pq-paired"

def paired_rank(scores, neg):
    # 原配对须优于同一批中抽到的一个标签无交集负例，使用原配对间隔。
    negative = scores.gather(1, neg[:, None]).flatten()
    return F.relu(.2 + negative - scores.diag()).mean()


class DeepITQPQModel(PairedBackbone):
    def __init__(self, weights, classes, device):
        super().__init__(weights, classes, device)
        self.heads = nn.ModuleDict({str(b): DeepITQPQ(b) for b in BITS})

    def optimizer(self):
        new = [p for n, p in self.named_parameters() if p.requires_grad and not n.startswith("student.")]
        return torch.optim.Adam([
            {"params": self.student.parameters(), "lr": 1e-5},
            {"params": new, "lr": 1e-4},
        ], weight_decay=.001)

    def loss(self, image, tokens, labels, rows, joint=True):
        iv, layers = visual_tokens(self.student, image, True)
        tv, text, padding = self.text_tokens(tokens)
        targets = self.purified_targets(image, labels)
        overlap = labels @ labels.T > 0
        neg = torch.multinomial((~overlap).float(), 1).flatten()
        tri = F.triplet_margin_loss(tv, iv, iv[neg], margin=2)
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
            terms = dict(triplet=tri, reconstruction=rec, interaction=inter)
            if joint:
                features = torch.cat((iv, tv))
                losses = {name: [] for name in ("adc", "hamming", "vertex", "pq_mse")}
                for head in self.heads.values():
                    z = head(features)
                    q = head.quantize(z)
                    _, zt = z.chunk(2)
                    qi, _ = q.chunk(2)
                    bi, bt = head.binary(z).chunk(2)
                    # 查询使用连续坐标，库使用硬码对应的重建；两个方向的 ADC 不互为转置。
                    t2i = -torch.cdist(zt, qi).square() / head.bits
                    ham = (bi @ bt.T) / head.bits
                    losses["adc"].append(paired_rank(t2i, neg))
                    losses["hamming"].append(paired_rank(ham.T, neg))
                    losses["vertex"].append((z.abs() - 1).square().mean())
                    losses["pq_mse"].append(F.mse_loss(q, z))
                terms.update({k: torch.stack(v).mean() for k, v in losses.items()})
            loss = sum(LOSS_WEIGHTS[k] * v for k, v in terms.items())
        return loss, {k: v.detach() for k, v in terms.items()}
