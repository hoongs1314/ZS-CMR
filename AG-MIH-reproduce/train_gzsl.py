"""固定三折的单折 CUDA 训练；不使用查询指标选择模型。"""
import argparse
from datetime import datetime
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from agmih.backbone import InceptionV3Regions
from agmih.gzsl_attributes import fit_attributes, class_prototypes
from agmih.gzsl_data import PairDataset
from agmih.gzsl_losses import paired_attribute_losses, paired_joint_losses
from agmih.gzsl_protocol import DATASETS, load_protocol, load_base, load_text_features, read_json, save_json, digest
from agmih.losses import training_statistics
from agmih.model import AGMIH
from agmih.runtime import cuda_device, set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--text-features", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--backbone-weights", type=Path, required=True, help="本地 torchvision Inception v3 state_dict")
    parser.add_argument("--fold", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/gzsl.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=2026, help="模型训练种子，与固定划分种子分开")
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--freeze-backbone", action="store_true")
    args = parser.parse_args()
    device = cuda_device(args.device)
    set_seed(args.seed)
    bundle = load_protocol(args.dataset, args.splits, args.fold)
    samples, texts = load_base(args.base, bundle)
    text_features, positions, text_meta = load_text_features(args.text_features, bundle, samples)
    config = read_json(args.config)
    train, seen = bundle["split"]["train"], bundle["split"]["seen_columns"]
    attributes, attribute_meta = fit_attributes(texts, train, config["max_attributes"], config["attribute_min_df"], config["attribute_max_df_ratio"])
    prototypes, category_text = class_prototypes(attributes, np.asarray(text_features[positions[train]]), bundle["labels"][train][:, seen])
    cfg = {**config, "visual_dim": 2048, "instances": 64, "text_dim": text_meta["text_dim"],
           "attributes": attributes.shape[1], "seen_classes": len(seen),
           "unseen_classes": len(bundle["split"]["unseen_columns"])}
    cooccurrence, similarity = training_statistics(torch.from_numpy(attributes).to(device), torch.from_numpy(category_text).to(device))
    prototypes = torch.from_numpy(prototypes).to(device)
    backbone = InceptionV3Regions(weights_path=args.backbone_weights)
    backbone.requires_grad_(not args.freeze_backbone)
    model = AGMIH(cfg, cooccurrence, backbone).to(device)
    dataset = PairDataset(train, samples, bundle["labels"], text_features, positions, args.image_root, attributes)
    loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True, num_workers=args.workers,
                        pin_memory=True, generator=torch.Generator().manual_seed(args.seed))
    out = args.output or Path(f"runs/{args.dataset}_fold{args.fold}_{datetime.now():%Y%m%d_%H%M%S_%f}")
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / "config.json", cfg)
    save_json(out / "attributes.json", attribute_meta)
    feature_signature = {"text": text_meta, "backbone_sha256": digest(args.backbone_weights),
                         "image_preprocess": "torchvision Inception_V3_Weights.IMAGENET1K_V1.transforms + transform_input=True",
                         "freeze_backbone": args.freeze_backbone}
    signature = {"dataset": args.dataset, "fold": args.fold, "split_seed": bundle["split_seed"],
                 "training_seed": args.seed, "split_sha256": bundle["sha256"],
                 "feature_signature": feature_signature, "requested_config": config,
                 "adaptation": "agmih_multilabel_text_proxy_v1"}
    run = {**signature, "status": "training", "torch": torch.__version__, "cuda": torch.version.cuda,
           "device": str(device), "gpu": torch.cuda.get_device_name(device),
           "samples": len(train), "epochs": cfg["pretrain_epochs"] + cfg["joint_epochs"]}
    save_json(out / "run.json", run)
    start = time.perf_counter()
    with (out / "train.jsonl").open("w", encoding="utf-8") as log:
        for phase, epochs in (("attributes", cfg["pretrain_epochs"]), ("joint", cfg["joint_epochs"])):
            if phase == "joint":
                model.initialize_refinements()
            parameters = list(model.streams[0].parameters()) if phase == "attributes" else list(model.streams.parameters())
            if not args.freeze_backbone:
                parameters += list(backbone.parameters())
            optimizer = torch.optim.Adam([p for p in parameters if p.requires_grad], lr=cfg["lr"], betas=(0.9, 0.99))
            for epoch in range(epochs):
                absolute_epoch = epoch + (0 if phase == "attributes" else cfg["pretrain_epochs"])
                for group in optimizer.param_groups:
                    group["lr"] = cfg["lr"] * 0.5 ** (absolute_epoch // 10)
                model.train()
                if args.freeze_backbone:
                    backbone.eval()
                totals, count = {}, 0
                for images, text, labels, target_attributes, _ in loader:
                    images, text = images.to(device), text.to(device)
                    target_attributes = target_attributes.to(device)
                    labels = labels[:, seen].to(device)
                    optimizer.zero_grad(set_to_none=True)
                    instances = backbone(images)
                    if phase == "attributes":
                        output = model.streams[0](instances, text, base=True)
                        losses = paired_attribute_losses(model, output, target_attributes, similarity)
                    else:
                        outputs = model(instances, text)
                        losses = paired_joint_losses(model, outputs, instances, target_attributes, labels, prototypes, similarity)
                    loss = sum(losses.values())
                    if not torch.isfinite(loss):
                        raise FloatingPointError("训练损失含 NaN/Inf")
                    loss.backward()
                    optimizer.step()
                    count += len(images)
                    for name, value in {"total": loss, **losses}.items():
                        totals[name] = totals.get(name, 0.0) + value.detach().item() * len(images)
                row = {"phase": phase, "epoch": absolute_epoch+1, "lr": optimizer.param_groups[0]["lr"],
                       **{k: v/count for k, v in totals.items()},
                       "template_clipped_fraction": model.streams[0].car.clipped_template_fraction()}
                import json
                line = json.dumps(row, allow_nan=False)
                log.write(line + "\n")
                log.flush()
                print(line, flush=True)
    torch.save({"model": model.state_dict(), "config": cfg, "signature": signature,
                "attributes": attribute_meta, "class_attribute_prototypes": prototypes.cpu()}, out / "last.pt")
    run.update(status="completed", elapsed_seconds=time.perf_counter()-start)
    save_json(out / "run.json", run)
    print(f"Completed fold {args.fold}: {out / 'last.pt'}", flush=True)


if __name__ == "__main__":
    main()
