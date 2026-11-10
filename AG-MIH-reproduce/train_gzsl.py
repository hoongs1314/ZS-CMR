"""固定三折的单折 CUDA 训练；不使用查询指标选择模型。"""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from agmih.backbone import InceptionV3Regions
from agmih.gzsl_attributes import fit_attributes, class_prototypes
from agmih.gzsl_data import PairDataset
from agmih.gzsl_losses import paired_attribute_losses, paired_joint_losses, paired_intermodal_loss
from agmih.gzsl_protocol import DATASETS, load_protocol, load_base, load_text_features, read_json, save_json, digest
from agmih.losses import training_statistics
from agmih.model import AGMIH
from agmih.runtime import cuda_device, set_seed
from agmih.gzsl_training import snapshot, state_digest, capture_rng, restore_rng, training_diagnostics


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
    parser.add_argument("--stop-after-alignment", action="store_true")
    parser.add_argument("--resume-alignment", type=Path, help="共同对齐阶段检查点，恢复联合阶段起点")
    parser.add_argument("--refinement-init", choices=("attributes", "aligned"))
    parser.add_argument("--refinement-alignment-weight", type=float, help="受控对照仅改变 HRN 对齐权重")
    args = parser.parse_args()
    device = cuda_device(args.device)
    set_seed(args.seed)
    bundle = load_protocol(args.dataset, args.splits, args.fold)
    samples, texts = load_base(args.base, bundle)
    text_features, positions, text_meta = load_text_features(args.text_features, bundle, samples)
    config = read_json(args.config)
    config.setdefault("atanh_mode", "inverse_square")
    config.setdefault("refinement_alignment_weight", 0.0)
    if args.refinement_init:
        config["refinement_init"] = args.refinement_init
    if args.refinement_alignment_weight is not None:
        config["refinement_alignment_weight"] = args.refinement_alignment_weight
    alignment_epochs = config.get("alignment_epochs", 0)
    init_source = config.get("refinement_init", "attributes")
    if (args.stop_after_alignment or args.resume_alignment or init_source == "aligned") and alignment_epochs < 1:
        raise ValueError("对齐阶段操作要求 alignment_epochs >= 1")
    if args.stop_after_alignment and args.resume_alignment:
        raise ValueError("不能同时停止在对齐阶段并恢复该阶段")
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
    fixed_batch = None
    if config.get("training_diagnostics", False):
        fixed_batch = next(iter(DataLoader(dataset, batch_size=32, shuffle=False,
                                          generator=torch.Generator().manual_seed(0))))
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
                 "adaptation": ("agmih_hrn_alignment_v2" if config["refinement_alignment_weight"] > 0
                                else "agmih_multilabel_text_proxy_v1")}
    attribute_state = None
    prefix = None
    if args.resume_alignment:
        prefix = torch.load(args.resume_alignment, map_location="cpu", weights_only=True)
        if prefix["stage"] != "alignment":
            raise ValueError("恢复文件必须来自基础流对齐阶段")
        for key in ("dataset", "fold", "training_seed", "split_sha256", "feature_signature"):
            if prefix["signature"][key] != signature[key]:
                raise ValueError(f"共同检查点的实验条件不一致：{key}")
        previous_config = dict(prefix["signature"]["requested_config"])
        previous_config.setdefault("atanh_mode", "legacy_minus_one")
        previous_config.setdefault("refinement_alignment_weight", 0.0)
        # 共同前缀没有训练 HRN；仅允许对照 HRN 初始化来源和后续对齐权重。
        comparison_keys = {"refinement_init", "refinement_alignment_weight"}
        expected = {k: v for k, v in previous_config.items() if k not in comparison_keys}
        actual = {k: v for k, v in config.items() if k not in comparison_keys}
        if expected != actual:
            raise ValueError("恢复时除细化初始化来源及HRN对齐权重外，配置必须相同")
        model.load_state_dict(prefix["model"])
        attribute_state = prefix["attribute_stream_state"]
        restore_rng(prefix["rng"], loader.generator, device)
        signature["alignment_checkpoint_sha256"] = digest(args.resume_alignment)
    run = {**signature, "status": "training", "torch": torch.__version__, "cuda": torch.version.cuda,
           "device": str(device), "gpu": torch.cuda.get_device_name(device),
           "samples": len(train), "epochs": cfg["pretrain_epochs"] + alignment_epochs + cfg["joint_epochs"]}
    save_json(out / "run.json", run)
    start = time.perf_counter()
    phases = [("attributes", cfg["pretrain_epochs"]), ("alignment", alignment_epochs), ("joint", cfg["joint_epochs"])]
    if args.resume_alignment:
        phases = phases[2:]
    elif args.stop_after_alignment:
        phases = phases[:2]
    offsets = {"attributes": 0, "alignment": cfg["pretrain_epochs"], "joint": cfg["pretrain_epochs"] + alignment_epochs}
    def write_diagnostics(label):
        if fixed_batch is not None:
            result = training_diagnostics(model, np.asarray(text_features[positions[train]]), fixed_batch, seen, device,
                                          bundle["labels"][train][:, seen])
            save_json(out / f"diagnostics_{label}.json", {"training_rows": train.tolist(), "streams": result})
            print("TRAINING_DIAGNOSTICS", label, json.dumps(result), flush=True)
    frozen_tta_hashes = None
    with (out / "train.jsonl").open("w", encoding="utf-8") as log:
        for phase, epochs in phases:
            if epochs == 0:
                continue
            if phase == "joint":
                source = attribute_state if init_source == "attributes" and attribute_state is not None else snapshot(model.streams[0])
                model.initialize_refinements(source)
                source_hash = state_digest(source)
                copies = [state_digest(stream.state_dict()) for stream in model.streams[1:]]
                if any(value != source_hash for value in copies):
                    raise RuntimeError("细化流参数复制校验失败")
                rng = capture_rng(loader.generator, device)
                save_json(out / "initialization.json", {"source": init_source, "source_sha256": source_hash,
                    "copy_sha256": copies, "base_sha256": state_digest(model.streams[0].state_dict()),
                    "backbone_sha256": state_digest(backbone.state_dict()),
                    "rng_sha256": state_digest({key: rng[key] for key in ("torch", "cuda", "loader")}),
                    "refinement_tta_frozen": all(not p.requires_grad for s in model.streams[1:] for p in s.tta.parameters())})
                frozen_tta_hashes = [state_digest(stream.tta.state_dict()) for stream in model.streams[1:]]
                write_diagnostics("joint_start")
            parameters = list(model.streams.parameters()) if phase == "joint" else list(model.streams[0].parameters())
            if not args.freeze_backbone:
                parameters += list(backbone.parameters())
            optimizer = torch.optim.Adam([p for p in parameters if p.requires_grad], lr=cfg["lr"], betas=(0.9, 0.99))
            for epoch in range(epochs):
                absolute_epoch = epoch + offsets[phase]
                for group in optimizer.param_groups:
                    group["lr"] = cfg["lr"] * 0.5 ** (absolute_epoch // 10)
                model.train()
                if args.freeze_backbone:
                    backbone.eval()
                totals, count = {}, 0
                row_order = hashlib.sha256()
                for images, text, labels, target_attributes, rows in loader:
                    row_order.update(rows.numpy().astype("<i8").tobytes())
                    images, text = images.to(device), text.to(device)
                    target_attributes = target_attributes.to(device)
                    labels = labels[:, seen].to(device)
                    optimizer.zero_grad(set_to_none=True)
                    instances = backbone(images)
                    if phase != "joint":
                        output = model.streams[0](instances, text, base=True)
                        losses = paired_attribute_losses(model, output, target_attributes, similarity)
                        if phase == "alignment":
                            losses["inter"] = paired_intermodal_loss(output["image_hash"], output["text_hash"], labels)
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
                       "template_clipped_fraction": model.streams[0].car.clipped_template_fraction(),
                       "samples": count, "steps": len(loader), "row_order_sha256": row_order.hexdigest()}
                line = json.dumps(row, allow_nan=False)
                log.write(line + "\n")
                log.flush()
                print(line, flush=True)
                if phase == "joint":
                    write_diagnostics(f"joint_epoch_{epoch+1}")
            if phase == "attributes":
                attribute_state = snapshot(model.streams[0])
            if phase == "alignment":
                write_diagnostics("alignment_end")
                torch.save({"stage": "alignment", "model": snapshot(model), "config": cfg,
                            "signature": signature, "attribute_stream_state": attribute_state,
                            "rng": capture_rng(loader.generator, device),
                            "class_attribute_prototypes": prototypes.cpu()}, out / "alignment.pt")
    if any(not torch.isfinite(p).all().item() for p in model.parameters()):
        raise FloatingPointError("结束时模型参数含 NaN/Inf")
    run["model_parameters_finite"] = True
    if frozen_tta_hashes is not None:
        run["frozen_tta_unchanged"] = frozen_tta_hashes == [state_digest(s.tta.state_dict()) for s in model.streams[1:]]
        if not run["frozen_tta_unchanged"]:
            raise RuntimeError("冻结 TTA 在联合训练中被修改")
    if args.stop_after_alignment:
        run.update(status="alignment_completed", elapsed_seconds=time.perf_counter()-start,
                   executed_epochs=cfg["pretrain_epochs"] + alignment_epochs)
        save_json(out / "run.json", run)
        print(f"Completed shared alignment: {out / 'alignment.pt'}", flush=True)
        return
    torch.save({"model": model.state_dict(), "config": cfg, "signature": signature,
                "attributes": attribute_meta, "class_attribute_prototypes": prototypes.cpu()}, out / "last.pt")
    run.update(status="completed", elapsed_seconds=time.perf_counter()-start,
               executed_epochs=sum(epochs for _, epochs in phases))
    save_json(out / "run.json", run)
    print(f"Completed fold {args.fold}: {out / 'last.pt'}", flush=True)


if __name__ == "__main__":
    main()
