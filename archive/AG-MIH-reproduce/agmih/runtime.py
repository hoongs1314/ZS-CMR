import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch


def cuda_device(name):
    device = torch.device(name)
    if device.type != "cuda":
        raise ValueError("本项目按用户要求仅使用 CUDA，请传入 --device cuda:0 或其他 CUDA 编号")
    if device.index is None:
        device = torch.device("cuda:0")
    if not torch.cuda.is_available() or device.index >= torch.cuda.device_count():
        raise RuntimeError(f"{device} 不可用，请检查 CUDA 版 PyTorch 和显卡；不会回退到 CPU")
    torch.cuda.set_device(device)
    return device


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, content):
    Path(path).write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


@torch.no_grad()
def encode_gallery(model, loader, text_vectors, device, stream_index=-1):
    from .metrics import binary_code
    model.eval()
    stream = model.streams[stream_index]
    text_codes = binary_code(stream.ath(stream.tta(text_vectors.to(device))))
    all_codes, all_labels = [], []
    for values, labels in loader:
        values = values.to(device, non_blocking=True)
        instances = model.backbone(values) if model.backbone is not None else values
        attributes = stream.car(instances)
        if stream_index in (0, -len(model.streams)):
            attributes = attributes * attributes.softmax(dim=1)
        hashes = stream.ath(attributes)
        if not torch.isfinite(hashes).all():
            raise FloatingPointError("评价编码存在 NaN/Inf")
        all_codes.append(binary_code(hashes).cpu())
        all_labels.append(labels)
    return text_codes.cpu(), torch.cat(all_codes), torch.cat(all_labels)
