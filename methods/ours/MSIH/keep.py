"""删除对训练关系贡献较少或与其余位重复的哈希位"""
import torch
from torch.nn.functional import normalize


def center(v):
    """去掉每维在本阶段训练行上的均值"""
    return v - v.mean(0)


def order(image, text, y, z):
    """用迹恒等式评估删位后的中心化核余弦"""
    i, t = (center(image.double()), center(text.double()))
    feature = i.T @ i * (t.T @ t)
    gain = i.new_zeros(i.shape[1])
    for x in (y, z):
        u = center(normalize(x.double()))
        gain += 0.5 * (i.T @ u * (t.T @ u)).sum(1) / (u.T @ u).norm().clamp_min(1e-12)
    active = torch.ones_like(gain)
    eye = torch.eye(len(gain), device=gain.device, dtype=gain.dtype)
    selected = []
    for _ in range(5):
        masks = active[None, :] - eye
        denom = (masks @ feature * masks).sum(1).clamp_min(1e-18).sqrt()
        score = masks @ gain / denom
        k = score.masked_fill(active < 0.5, -torch.inf).argmax()
        selected.append(k)
        active[k] = 0
    return torch.stack(selected)
