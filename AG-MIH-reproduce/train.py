"""两阶段 CUDA 训练。默认只训练，未见类检索由 evaluate.py 独立执行。"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from agmih.data import load_data, VisualDataset
from agmih.losses import training_statistics, pretrain_losses, joint_losses
from agmih.model import AGMIH
from agmih.runtime import cuda_device, set_seed, sha256_file, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/simulation.json")
    parser.add_argument("--data", default="data/simulation.npz")
    parser.add_argument("--output")
    parser.add_argument("--device", default="cuda:0", help="CUDA 设备编号，默认本机第一张显卡")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--imagenet", action="store_true", help="原图模式下载/使用 torchvision ImageNet 骨干权重")
    parser.add_argument("--backbone-weights", help="原图模式的本地 torchvision Inception v3 state_dict")
    parser.add_argument("--freeze-backbone", action="store_true", help="冻结骨干；属于固定特征适配设置")
    args = parser.parse_args()
    device = cuda_device(args.device)
    set_seed(args.seed)
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    cfg.setdefault("atanh_mode", "inverse_square")
    data = load_data(args.data, cfg)
    out = Path(args.output or f"runs/{datetime.now():%Y%m%d_%H%M%S_%f}_seed{args.seed}")
    out.mkdir(parents=True, exist_ok=False)
    # 权重下载缓存限定于项目运行目录。
    torch.hub.set_dir(str(out / "torch_cache"))
    images_mode = "train_images" in data
    backbone = None
    if images_mode:
        if cfg["visual_dim"] != 2048 or cfg["instances"] != 64:
            raise ValueError("Inception v3 原图路径需要 visual_dim=2048、instances=64")
        if not args.imagenet and not args.backbone_weights:
            raise ValueError("原图路径需明确提供 --imagenet 或 --backbone-weights")
        from agmih.backbone import InceptionV3Regions
        backbone = InceptionV3Regions(args.imagenet, args.backbone_weights)
        backbone.requires_grad_(not args.freeze_backbone)
    elif args.imagenet or args.backbone_weights or args.freeze_backbone:
        raise ValueError("骨干选项仅适用于原图输入")

    seen = data["seen_ids"]
    class_attributes = torch.from_numpy(data["class_attributes"][seen]).float().to(device)
    text = torch.from_numpy(data["class_text"][seen]).float().to(device)
    label_lookup = torch.full((len(data["class_text"]),), -1, dtype=torch.long, device=device)
    label_lookup[torch.as_tensor(seen, device=device)] = torch.arange(len(seen), device=device)
    train_labels = label_lookup[torch.as_tensor(data["train_labels"], device=device)]
    cooccurrence, similarity = training_statistics(class_attributes[train_labels], text)
    model = AGMIH(cfg, cooccurrence, backbone).to(device)
    dataset = VisualDataset(data, "train", Path(args.data).resolve().parent)
    loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True,
                        num_workers=args.workers, pin_memory=True,
                        generator=torch.Generator().manual_seed(args.seed))
    metadata = {"config": cfg, "arguments": vars(args), "data_path": str(Path(args.data).resolve()),
                "data_sha256": sha256_file(args.data), "data_kind": str(data.get("data_kind", "external")),
                "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
                "cuda_runtime": torch.version.cuda, "device": str(device),
                "gpu": torch.cuda.get_device_name(device), "images_mode": images_mode,
                "train_samples": len(dataset), "seen_ids": seen.tolist(),
                "unseen_ids": data["unseen_ids"].tolist(), "total_parameters": sum(p.numel() for p in model.parameters()),
                "status": "training", "implementation": "paper_equations_with_documented_assumptions"}
    write_json(out / "run.json", metadata)
    write_json(out / "config.json", cfg)
    print(f"CUDA device={device}; GPU={metadata['gpu']}; run={out}", flush=True)
    start = time.perf_counter()
    step = 0
    with (out / "train.jsonl").open("w", encoding="utf-8") as log:
        for phase, epochs in [("attributes", cfg["pretrain_epochs"]), ("joint", cfg["joint_epochs"])]:
            if phase == "joint":
                model.initialize_refinements()
            parameters = list(model.streams[0].parameters()) if phase == "attributes" else list(model.streams.parameters())
            if backbone is not None and not args.freeze_backbone:
                parameters += list(backbone.parameters())
            optimizer = torch.optim.Adam([p for p in parameters if p.requires_grad], lr=cfg["lr"], betas=(0.9, 0.99))
            # 每阶段重建 Adam，但学习率衰减按总 epoch 计数，累计 40 epochs。
            for epoch in range(epochs):
                global_epoch = epoch + (0 if phase == "attributes" else cfg["pretrain_epochs"])
                lr = cfg["lr"] * (0.5 ** (global_epoch // 10))
                for group in optimizer.param_groups:
                    group["lr"] = lr
                model.train()
                if backbone is not None and args.freeze_backbone:
                    backbone.eval()
                totals = {}
                samples = 0
                for values, labels in loader:
                    values = values.to(device, non_blocking=True)
                    labels = label_lookup[labels.to(device)]
                    instances = backbone(values) if backbone is not None else values
                    optimizer.zero_grad(set_to_none=True)
                    if phase == "attributes":
                        output = model.streams[0](instances, text, base=True)
                        losses = pretrain_losses(model, output, class_attributes[labels], class_attributes, similarity)
                    else:
                        outputs = model(instances, text)
                        losses = joint_losses(model, outputs, instances, labels, class_attributes[labels], class_attributes, similarity)
                    loss = sum(losses.values())
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Loss NaN/Inf at {phase}/{epoch}/{step}")
                    loss.backward()
                    for parameter in parameters:
                        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                            raise FloatingPointError(f"Gradient NaN/Inf at step {step}")
                    optimizer.step()
                    batch = len(labels)
                    samples += batch
                    for name, value in {"total": loss, **losses}.items():
                        totals[name] = totals.get(name, 0.0) + value.detach().item() * batch
                    step += 1
                row = {"phase": phase, "epoch": global_epoch + 1, "lr": lr,
                       **{name: value / samples for name, value in totals.items()},
                       "template_clipped_fraction": model.streams[0].car.clipped_template_fraction(),
                       "mu": [stream.ath.mu.item() for stream in model.streams]}
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                print(json.dumps(row, allow_nan=False), flush=True)
    # 固定末轮权重，不根据未见类别 mAP 选择模型。
    torch.save({"model": model.state_dict(), "config": cfg, "images_mode": images_mode,
                "seen_ids": seen.tolist(), "seed": args.seed,
                "data_sha256": metadata["data_sha256"]}, out / "last.pt")
    metadata.update(status="completed", elapsed_seconds=time.perf_counter()-start,
                    steps=step, peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(device))
    write_json(out / "run.json", metadata)
    print(f"Completed: {out / 'last.pt'}", flush=True)


if __name__ == "__main__":
    main()
