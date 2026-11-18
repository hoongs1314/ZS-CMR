import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from agmih.data import load_data, VisualDataset
from agmih.metrics import evaluate_distances, hamming_sum
from agmih.model import AGMIH
from agmih.runtime import cuda_device, encode_gallery, sha256_file, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default="data/simulation.npz")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--stream", type=int, default=-1, help="默认最后细化流；0 为基础流诊断")
    parser.add_argument("--output")
    args = parser.parse_args()
    device = cuda_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = checkpoint["config"]
    cfg = dict(cfg)
    cfg.setdefault("atanh_mode", "legacy_minus_one")  # 未指定激活模式的检查点使用 legacy_minus_one。
    data = load_data(args.data, cfg)
    if sha256_file(args.data) != checkpoint["data_sha256"]:
        raise ValueError("评价数据与本次训练记录不一致，请使用相同的数据归档")
    backbone = None
    if checkpoint["images_mode"]:
        from agmih.backbone import InceptionV3Regions
        backbone = InceptionV3Regions(pretrained=False)
    model = AGMIH(cfg, torch.zeros(cfg["attributes"], cfg["attributes"]), backbone)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    stream = args.stream % len(model.streams)
    if not -len(model.streams) <= args.stream < len(model.streams):
        raise ValueError("stream 越界")
    loader = DataLoader(VisualDataset(data, "gallery", Path(args.data).resolve().parent),
                        batch_size=cfg["batch_size"], shuffle=False, num_workers=0, pin_memory=True)
    unseen = data["unseen_ids"]
    text_codes, image_codes, gallery_labels = encode_gallery(
        model, loader, torch.from_numpy(data["class_text"][unseen]).float(), device, stream)
    distances = hamming_sum(text_codes.to(device), image_codes.to(device)).cpu().numpy()
    if not np.isfinite(distances).all():
        raise FloatingPointError("距离矩阵存在 NaN/Inf")
    metrics, ranks = evaluate_distances(distances, unseen, gallery_labels.numpy())
    metrics.update(data_kind=str(data.get("data_kind", "external")), stream=stream,
                   bits=cfg["bits"], instances=cfg["instances"],
                   unique_image_bags=int(torch.unique(image_codes.flatten(1), dim=0).shape[0]),
                   unique_text_codes=int(torch.unique(text_codes, dim=0).shape[0]),
                   image_bit_positive_fraction=float((image_codes > 0).float().mean()),
                   tie_policy="stable database order", data_sha256=checkpoint["data_sha256"],
                   checkpoint=str(Path(args.checkpoint).resolve()))
    out = Path(args.output or Path(args.checkpoint).parent / f"eval_{datetime.now():%Y%m%d_%H%M%S_%f}")
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "metrics.json", metrics)
    np.savez_compressed(out / "retrieval.npz", text_codes=text_codes.numpy(), image_codes=image_codes.numpy(),
                        distances=distances, ranks=ranks, query_labels=unseen, gallery_labels=gallery_labels.numpy(),
                        gallery_ids=data["gallery_ids"])
    print(f"TBIR mAP@ALL={metrics['map_all']:.6f}; stream={stream}; output={out}")


if __name__ == "__main__":
    main()
