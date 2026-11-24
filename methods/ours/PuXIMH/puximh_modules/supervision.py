"""逐模块验证的训练期监督；查询编码、校准与正式评价沿用 PuXIMH。"""
import re
from functools import lru_cache

import torch
import torch.nn.functional as F

from methods.ours.PuXIMH.model import LOSS_WEIGHTS, PuXIMH, paired_rank
from methods.papers.PuXIM.model_ml import clip, visual_tokens
from methods.papers._shared.training_clip.clip import _tokenizer

# 固定先验，余弦尺度相对同一查询的真实配对计算。
SOFT_WEIGHT = 0.25
SOFT_MARGIN = 0.1
TEACHER_TEMPERATURE = 0.07
FALSE_NEGATIVE_GAP = 0.02
CLASS_PATCHES = 30
TOTAL_PATCHES = 59
WORDS_PER_TEXT = 4
PROMPT_BATCH = 32
STOP = frozenset("""a an the and or of at in into out on from for to as is are was were be
been being with without by that this these those it its their his her my your our they them
who which while there here some many several very also one two three another each both next
near around over under between along behind beside up down off through has have had can
will do does did photo photos photograph photography picture pictures image images flickr
www com jpg jpeg img dsc nikon canon camera uploaded upload geotagged tags tag""".split())


@lru_cache(maxsize=4096)
def content_words(token_ids):
    """从真实截断序列重组完整 BPE 词，丢弃末尾被 77-token 上限截断的残词。"""
    end = token_ids.index(max(token_ids))
    words, pieces = [], []
    for token in token_ids[1:end]:
        pieces.append(token)
        if _tokenizer.decoder[token].endswith("</w>"):
            word = _tokenizer.decode(pieces).strip().lower()
            pieces = []
            if len(word) >= 2 and re.fullmatch(r"[^\W\d_]+", word) and word not in STOP and word not in words:
                words.append(word)
                if len(words) == WORDS_PER_TEXT:
                    break
    return tuple(words)


def soft_rank(student, teacher, overlap, same):
    teacher = teacher.detach()
    paired = teacher.diag()[:, None]
    positive = overlap & ~same
    negative = ~overlap & (teacher < paired - FALSE_NEGATIVE_GAP)
    weights = torch.sigmoid((teacher - paired) / TEACHER_TEMPERATURE) * positive
    # 正例置信度按每个有效正负组合加权；不按权重和归一，以保留低置信度的衰减。
    cost = F.relu(SOFT_MARGIN + student[:, None, :] - student[:, :, None])
    pairs = positive.sum(1) * negative.sum(1)
    per_query = (cost * weights[:, :, None] * negative[:, None, :]).sum((1, 2)) / pairs.clamp_min(1)
    valid = pairs > 0
    return per_query.sum() / valid.sum().clamp_min(1), valid.float().mean()


def class_scores(projected, prototypes, labels):
    return ((projected @ prototypes.T) * labels[:, None]).sum(-1) / labels.sum(-1, keepdim=True)


def mask_from_scores(category, content, valid):
    if category.size(1) != 196:
        raise ValueError("当前固定预算对应 ViT-B/16 的 196 个 patch")
    keep = torch.zeros_like(category, dtype=torch.bool)
    keep.scatter_(1, category.topk(CLASS_PATCHES, dim=1).indices, True)
    extra = content.masked_fill(keep, -torch.inf).topk(TOTAL_PATCHES - CLASS_PATCHES, dim=1).indices
    keep.scatter_(1, extra, True)
    original = torch.zeros_like(keep).scatter_(1, category.topk(TOTAL_PATCHES, dim=1).indices, True)
    return torch.where(valid[:, None], keep, original), original


def purify(layers, keep):
    result = []
    mask = keep[:, :, None]
    count = mask.sum(1, keepdim=True)
    for layer in layers:
        patches = layer[:, 1:]
        mean = (patches * mask).sum(1, keepdim=True) / count
        var = ((patches - mean).square() * mask).sum(1, keepdim=True) / count
        result.append(((patches - mean) / torch.sqrt(var + 1e-6)) * mask)
    return result


class Supervision(PuXIMH):
    @torch.no_grad()
    def teacher_targets(self, image, tokens, labels):
        if self.variant == "bidir":
            return self.purified_targets(image, labels), None, {}
        teacher_image, layers = visual_tokens(self.teacher, image)
        projected = F.normalize(layers[-1][:, 1:] @ self.teacher.visual.proj, dim=-1)
        category = class_scores(projected, self.prototypes, labels)
        if self.variant == "soft":
            keep = torch.zeros_like(category, dtype=torch.bool)
            keep.scatter_(1, category.topk(TOTAL_PATCHES, dim=1).indices, True)
            teacher_text = self.teacher.encode_text(tokens)
            with torch.autocast(image.device.type, enabled=False):
                scores = F.normalize(teacher_image.float()) @ F.normalize(teacher_text.float()).T
            return purify(layers, keep), scores, {}

        # 单次最多 4B 个短提示；批内共用相同词，分块冻结前向，不引入随机数。
        words = [content_words(tuple(row)) for row in tokens.tolist()]
        dictionary = list(dict.fromkeys(word for row in words for word in row))
        content = torch.zeros_like(category)
        valid = torch.zeros(len(category), dtype=torch.bool, device=image.device)
        if dictionary:
            prompts = clip.tokenize(["a photo of " + word for word in dictionary], truncate=True)
            vectors = torch.cat([self.teacher.encode_text(chunk.to(image.device)) for chunk in prompts.split(PROMPT_BATCH)])
            index = {word: j for j, word in enumerate(dictionary)}
            ids = [[index[word] for word in row] + [-1] * (WORDS_PER_TEXT - len(row)) for row in words]
            ids = torch.tensor(ids, device=image.device)
            vectors = F.normalize(vectors, dim=-1)[ids.clamp_min(0)]
            # 每个空间位置取其最匹配的内容词；平坦响应回退到类别净化。
            responses = (projected @ vectors.transpose(1, 2)).masked_fill(ids[:, None] < 0, -torch.inf)
            content = responses.amax(-1)
            valid = (ids[:, 0] >= 0) & (content.amax(1) > content.amin(1))
            content = torch.where(valid[:, None], content, torch.zeros_like(content))
        keep, original = mask_from_scores(category, content, valid)
        stats = {"patch_text_valid": valid.float().mean(),
                 "patch_changed_count": (keep & ~original).sum(1).float().mean()}
        return purify(layers, keep), None, stats

    def loss(self, image, tokens, labels, rows, joint=True):
        iv, layers = visual_tokens(self.student, image, True)
        tv, text, padding = self.text_tokens(tokens)
        targets, teacher, stats = self.teacher_targets(image, tokens, labels)
        overlap = labels @ labels.T > 0
        neg = torch.multinomial((~overlap).float(), 1).flatten()
        symmetric = self.variant != "patch"
        tri = F.triplet_margin_loss(tv, iv, iv[neg], margin=2)
        if symmetric:
            tri = (tri + F.triplet_margin_loss(iv, tv, tv[neg], margin=2)) / 2
        rec = sum(F.mse_loss(layer[:, 1:].float(), target.float()) for layer, target in zip(layers, targets))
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
                    zi, zt = z.chunk(2)
                    qi, qt = q.chunk(2)
                    bi, bt = head.binary(z).chunk(2)
                    ham = (bi @ bt.T) / head.bits
                    adc = paired_rank(-torch.cdist(zt, qi).square() / head.bits, neg)
                    hamming = paired_rank(ham.T, neg)
                    if symmetric:
                        adc = (adc + paired_rank(-torch.cdist(zi, qt).square() / head.bits, neg)) / 2
                        hamming = (hamming + paired_rank(ham, neg)) / 2
                    losses["adc"].append(adc)
                    losses["hamming"].append(hamming)
                    losses["vertex"].append((z.abs() - 1).square().mean())
                    losses["pq_mse"].append(F.mse_loss(q, z))
                terms.update({k: torch.stack(v).mean() for k, v in losses.items()})
            loss = sum(LOSS_WEIGHTS[k] * v for k, v in terms.items())
            if self.variant == "soft":
                student = F.normalize(iv.float()) @ F.normalize(tv.float()).T
                same = rows[:, None] == rows
                i2t, valid_i = soft_rank(student, teacher, overlap, same)
                t2i, valid_t = soft_rank(student.T, teacher.T, overlap, same)
                terms["soft_rank"] = (i2t + t2i) / 2
                loss = loss + SOFT_WEIGHT * terms["soft_rank"]
                stats["soft_valid_queries"] = (valid_i + valid_t) / 2
        return loss, {k: v.detach() for k, v in {**terms, **stats}.items()}


def build_supervision(variant, weights, classes, device):
    if variant not in {"bidir", "soft", "patch"}:
        raise ValueError(variant)
    model = Supervision(weights, classes, device).to(device)
    model.variant = variant
    return model
