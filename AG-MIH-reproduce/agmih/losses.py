import torch
from torch.nn import functional as F


def attribute_bce(prediction, target):
    return F.binary_cross_entropy(prediction.clamp(1e-6, 1 - 1e-6), target, reduction="none")


def training_statistics(image_attributes, category_text):
    # 式 (3) 只统计训练图像，P(i|k) 的分母位于 k 轴。
    cooccurrence = image_attributes.T @ image_attributes
    cooccurrence = cooccurrence / image_attributes.sum(0).clamp_min(1)[None, :]
    cooccurrence.fill_diagonal_(0)
    text = F.normalize(category_text, dim=-1)
    return cooccurrence, text @ text.T


def pretrain_losses(model, output, image_attributes, class_attributes, similarity):
    ial_bce = attribute_bce(output["bag"], image_attributes).sum(-1).mean()
    template = model.streams[0].car.template_loss(similarity)
    tal = attribute_bce(output["text_attributes"], class_attributes).sum()
    return {"ial_bce": ial_bce, "template": template, "tal": tal}


def intermodal_loss(image_hash, text_hash, labels):
    # 式 (12)-(14)：先对区域分数做 softmax 聚合，随后做成对 logistic 损失。
    local = 0.5 * torch.einsum("bml,sl->bms", image_hash, text_hash)
    scores = (local.softmax(1) * local).sum(1)
    target = F.one_hot(labels, num_classes=text_hash.shape[0]).to(scores.dtype)
    return (F.softplus(scores) - target * scores).sum(-1).mean()


@torch.no_grad()
def pseudo_supervision(previous_attributes, visual_instances, bag_attributes, threshold=0.7):
    confidence, anchor_index = previous_attributes.max(dim=1)
    normalized = F.normalize(visual_instances, dim=-1)
    anchor = normalized.gather(1, anchor_index[..., None].expand(-1, -1, normalized.shape[-1]))
    cosine = torch.einsum("bmc,bkc->bmk", normalized, anchor)
    pseudo = (cosine > threshold).to(previous_attributes.dtype) * bag_attributes[:, None, :]
    return pseudo, confidence


def refinement_losses(output, previous, instances, bag_attributes, class_attributes, threshold):
    pseudo, confidence = pseudo_supervision(previous["attributes"], instances, bag_attributes, threshold)
    # 式 (15) 的 ξ 按文字说明取上一流对应属性的最高区域分数。
    att = (attribute_bce(output["attributes"], pseudo) * confidence[:, None, :]).sum(-1).mean()
    # 式 (17) 的 softmax 不改变 argmax；仅使用已见类别属性模板。
    category = (pseudo @ class_attributes.T).argmax(-1)
    same = (category[:, :, None] == category[:, None, :]).to(instances.dtype)
    attributes = F.normalize(output["attributes"], dim=-1)
    modified_cosine = attributes @ attributes.transpose(1, 2) - same
    hashes = output["image_hash"]
    correlation = 0.5 * (hashes @ hashes.transpose(1, 2))
    # 保留式 (16) 的全部有序区域对，包括对角线。
    decorrelation = (correlation * modified_cosine).sigmoid().sum((1, 2)).mean()
    return att, decorrelation


def joint_losses(model, outputs, instances, labels, image_attributes, class_attributes, similarity):
    losses = pretrain_losses(model, outputs[0], image_attributes, class_attributes, similarity)
    losses["inter"] = intermodal_loss(outputs[0]["image_hash"], outputs[0]["text_hash"], labels)
    for u in range(1, len(outputs)):
        att, de = refinement_losses(outputs[u], outputs[u-1], instances, image_attributes,
                                    class_attributes, model.cfg["pseudo_threshold"])
        losses[f"att_{u}"] = att
        losses[f"de_{u}"] = de
    return losses
