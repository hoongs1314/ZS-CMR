"""固定多标签图文基准适配；原论文损失入口保留在 losses.py。"""
from torch.nn import functional as F

from .losses import attribute_bce, refinement_losses


def paired_attribute_losses(model, output, attributes, similarity):
    return {"ial_bce": attribute_bce(output["bag"], attributes).sum(-1).mean(),
            "template": model.streams[0].car.template_loss(similarity),
            "tal": attribute_bce(output["text_attributes"], attributes).sum(-1).mean()}


def paired_intermodal_loss(image_hash, text_hash, seen_labels):
    # 类别文本候选替换为 batch 的真实样本文本；共有任一已见标签即为正对。
    local = 0.5 * (image_hash @ text_hash.T)
    scores = (local.softmax(1) * local).sum(1)
    target = (seen_labels @ seen_labels.T > 0).to(scores.dtype)
    return (F.softplus(scores) - target * scores).sum(-1).mean()


def paired_joint_losses(model, outputs, instances, attributes, seen_labels, prototypes, similarity):
    losses = paired_attribute_losses(model, outputs[0], attributes, similarity)
    losses["inter"] = paired_intermodal_loss(outputs[0]["image_hash"], outputs[0]["text_hash"], seen_labels)
    for u in range(1, len(outputs)):
        att, de = refinement_losses(outputs[u], outputs[u-1], instances, attributes, prototypes,
                                    model.cfg["pseudo_threshold"])
        losses[f"att_{u}"], losses[f"de_{u}"] = att, de
        # 适配开关：在每个 HRN 实际使用的输入上持续约束图文关系。
        weight = model.cfg.get("refinement_alignment_weight", 0.0)
        if weight > 0:
            losses[f"inter_{u}"] = weight * paired_intermodal_loss(
                outputs[u]["image_hash"], outputs[u]["text_hash"], seen_labels)
    return losses
