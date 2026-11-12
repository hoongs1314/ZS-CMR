"""需用户自行运行的 CUDA 检查：形状、公式、梯度与检索方向。"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from agmih.losses import training_statistics, joint_losses, pseudo_supervision
from agmih.metrics import hamming_sum, evaluate_distances
from agmih.model import AGMIH, feature_map_to_instances
from agmih.runtime import cuda_device, set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/smoke.json")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--backbone", action="store_true", help="额外检查原图骨干，不下载预训练权重")
    args = parser.parse_args()
    device = cuda_device(args.device)
    set_seed(17)
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    k, s, c, m = cfg["attributes"], cfg["seen_classes"], cfg["visual_dim"], cfg["instances"]
    class_attributes = torch.randint(0, 2, (s, k), device=device).float()
    text = torch.randn(s, cfg["text_dim"], device=device)
    labels = torch.tensor([0, 1], device=device)
    cooccurrence, similarity = training_statistics(class_attributes[labels], text)
    model = AGMIH(cfg, cooccurrence).to(device)
    model.initialize_refinements()
    instances = torch.randn(2, m, c, device=device, requires_grad=True)
    outputs = model(instances, text)
    assert len(outputs) == cfg["refinements"] + 1
    assert outputs[-1]["image_hash"].shape == (2, m, cfg["bits"])
    assert outputs[-1]["text_hash"].shape == (s, cfg["bits"])
    assert (outputs[0]["bag"] <= 1 / m + 1e-6).all(), "保留式 (5) 的 1/M"
    pseudo, confidence = pseudo_supervision(outputs[0]["attributes"], instances, class_attributes[labels])
    assert not pseudo.requires_grad and not confidence.requires_grad
    assert (pseudo * (1 - class_attributes[labels, None])).sum() == 0
    losses = joint_losses(model, outputs, instances, labels, class_attributes[labels], class_attributes, similarity)
    total = sum(losses.values())
    assert torch.isfinite(total)
    total.backward()
    assert instances.grad is not None and torch.isfinite(instances.grad).all()
    for index, stream in enumerate(model.streams):
        assert stream.car.fc.weight.grad is not None, f"CAR stream {index} 无梯度"
        assert stream.ath.layers[0].weight.grad is not None, f"ATH stream {index} 无梯度"
        for parameter in stream.parameters():
            assert parameter.grad is None or torch.isfinite(parameter.grad).all()
    # 用显式逐比特计数核对式 (19)，避免距离方向和整数溢出错误。
    tc = torch.tensor([[1, -1], [-1, 1]], device=device)
    ic = torch.tensor([[[1, -1], [1, -1]], [[-1, 1], [-1, 1]]], device=device)
    fast = hamming_sum(tc, ic)
    brute = (tc[:, None, None, :] != ic[None]).sum((-1, -2))
    assert torch.equal(fast, brute.float())
    metrics, _ = evaluate_distances(fast.cpu().numpy(), np.array([0, 1]), np.array([0, 1]))
    assert metrics["map_all"] == 1.0
    fmap = torch.arange(24, device=device).reshape(1, 3, 2, 4)
    assert torch.equal(feature_map_to_instances(fmap)[0, 3], fmap[0, :, 0, 3])
    if args.backbone:
        from agmih.backbone import InceptionV3Regions
        backbone = InceptionV3Regions().to(device).eval()
        with torch.no_grad():
            features = backbone(torch.randn(1, 3, 299, 299, device=device))
        assert features.shape == (1, 64, 2048)
    print(f"CUDA checks passed: {device}; streams={len(outputs)}; loss={total.item():.6f}")


if __name__ == "__main__":
    main()
