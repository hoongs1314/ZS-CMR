"""阶段检查点与固定训练样本诊断；不使用查询集选择模型。"""
import hashlib
import random

import numpy as np
import torch


def snapshot(module):
    return {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}


def state_digest(state):
    value = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        value.update(key.encode())
        value.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()


def capture_rng(generator, device):
    numpy_state = np.random.get_state()
    return {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(device),
            "loader": generator.get_state(), "python": random.getstate(),
            "numpy": [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]]}


def restore_rng(state, generator, device):
    torch.set_rng_state(state["torch"].cpu())
    torch.cuda.set_rng_state(state["cuda"].cpu(), device)
    generator.set_state(state["loader"].cpu())
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state((numpy_state[0], np.asarray(numpy_state[1], dtype=np.uint32), *numpy_state[2:]))


@torch.no_grad()
def training_diagnostics(model, text_features, fixed_batch, seen, device, train_labels=None):
    """5000条训练文本的编码分布，以及固定32个训练样本的图文分数。"""
    was_training = model.training
    backbone_training = model.backbone.training
    model.eval()
    images, text, labels, _, _ = fixed_batch
    instances = model.backbone(images.to(device))
    outputs = model(instances, text.to(device))
    labels = labels[:, seen].to(device)
    positive = labels @ labels.T > 0
    result = {}
    for index, stream in enumerate(model.streams):
        codes = []
        for start in range(0, len(text_features), 256):
            features = torch.as_tensor(text_features[start:start+256], device=device)
            hashes = stream.ath(stream.tta(features))
            if not torch.isfinite(hashes).all():
                raise FloatingPointError("训练诊断编码含 NaN/Inf")
            codes.append(torch.where(hashes >= 0, 1, -1).to(torch.int8).cpu().numpy())
        codes = np.concatenate(codes)
        _, inverse, counts = np.unique(codes, axis=0, return_inverse=True, return_counts=True)
        output = outputs[index]
        local = 0.5 * (output["image_hash"] @ output["text_hash"].T)
        scores = (local.softmax(1) * local).sum(1)
        pos = scores[positive].mean().item()
        neg = scores[~positive].mean().item() if (~positive).any() else None
        image_binary = torch.where(output["image_hash"] >= 0, 1., -1.).sum(1)
        text_binary = torch.where(output["text_hash"] >= 0, 1., -1.)
        binary_scores = image_binary @ text_binary.T
        binary_gap = (binary_scores[positive].mean()-binary_scores[~positive].mean()).item() if (~positive).any() else None
        collision = None
        if train_labels is not None:
            assert len(train_labels) == len(codes)
            label_tensor = torch.as_tensor(train_labels, device=device, dtype=torch.float32)
            groups = torch.as_tensor(inverse, device=device)
            positions = torch.arange(len(codes), device=device)
            bad, unrelated = 0, 0
            for start in range(0, len(codes), 256):
                end = min(start+256, len(codes))
                upper = positions[start:end, None] < positions[None, :]
                disjoint = (label_tensor[start:end] @ label_tensor.T == 0) & upper
                bad += ((groups[start:end, None] == groups[None, :]) & disjoint).sum().item()
                unrelated += disjoint.sum().item()
            collision = {"disjoint_label_same_code_pairs": bad, "all_disjoint_label_pairs": unrelated,
                         "rate": bad/unrelated if unrelated else None}
        result[str(index)] = {"unique_codes": len(counts),
                              "constant_bits": int((codes.max(0) == codes.min(0)).sum()),
                              "dominant_code_fraction": float(counts.max()/len(codes)),
                              "positive_score_mean": pos, "negative_score_mean": neg,
                              "positive_minus_negative": None if neg is None else pos-neg,
                              "binary_positive_minus_negative": binary_gap, "semantic_collision": collision}
    model.train(was_training)
    model.backbone.train(backbone_training)
    return result
