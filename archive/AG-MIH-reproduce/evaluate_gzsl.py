"""固定完整库的双向检索；区域码之和用于精确计算汉明距离和，不再二值化。"""
# 重评直接读取已有表示并调用指标模块，不构建或训练模型。
import sys as _v11_sys
if '--reevaluate-v11' in _v11_sys.argv:
    from pathlib import Path as _v11_Path
    import runpy as _v11_runpy
    _v11_sys.argv.remove('--reevaluate-v11')
    _v11_runpy.run_path(str(_v11_Path(__file__).with_name('reevaluate_v11.py')), run_name='__main__')
    raise SystemExit(0)

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from agmih.backbone import InceptionV3Regions
from agmih.gzsl_data import PairDataset
from agmih.gzsl_metrics import evaluate_direction
from agmih.gzsl_protocol import load_protocol, load_base, load_text_features, save_json, digest, require
from agmih.metrics import binary_code
from agmih.model import AGMIH
from agmih.runtime import cuda_device


@torch.inference_mode()
def encode(model, loader, device, stream_index):
    model.eval()
    stream = model.streams[stream_index]
    image_sums, text_codes, all_rows = [], [], []
    for images, text, _, _, rows in loader:
        features = model.backbone(images.to(device))
        attributes = stream.car(features)
        if stream_index == 0:
            attributes = attributes * attributes.softmax(1)
        image_hash = stream.ath(attributes)
        text_hash = stream.ath(stream.tta(text.to(device)))
        if not torch.isfinite(image_hash).all() or not torch.isfinite(text_hash).all():
            raise FloatingPointError("编码含 NaN/Inf")
        # 每位是区域码的整数和；保留式(19)排名，不是全局 sign 哈希。
        image_sums.append(binary_code(image_hash).to(torch.int16).sum(1).to(torch.int16).cpu().numpy())
        text_codes.append(binary_code(text_hash).cpu().numpy())
        all_rows.append(rows.numpy())
    return np.concatenate(image_sums), np.concatenate(text_codes), np.concatenate(all_rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--text-features", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--stream", type=int, default=-1)
    parser.add_argument("--topk", type=int, default=50, help="0=mAP@ALL；默认与现有基准比较入口一致为50")
    parser.add_argument("--protocol", choices=("unified", "domain"), default="unified")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    device = cuda_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg, signature = checkpoint["config"], checkpoint["signature"]
    cfg = dict(cfg)
    cfg.setdefault("atanh_mode", "legacy_minus_one")  # 未指定激活模式的检查点使用 legacy_minus_one。
    bundle = load_protocol(signature["dataset"], args.splits, signature["fold"])
    require(bundle["sha256"] == signature["split_sha256"], "检查点与固定划分不同")
    samples, texts = load_base(args.base, bundle)
    text_features, positions, text_meta = load_text_features(args.text_features, bundle, samples)
    require(text_meta == signature["feature_signature"]["text"], "评价文本特征不同于训练")
    del texts
    model = AGMIH(cfg, torch.zeros(cfg["attributes"], cfg["attributes"]), InceptionV3Regions())
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    require(-len(model.streams) <= args.stream < len(model.streams), "stream 越界")
    stream = args.stream % len(model.streams)
    require(args.topk >= 0, "Top-K 必须非负")
    codes = {}
    for subset in ("query", "gallery"):
        dataset = PairDataset(bundle["split"][subset], samples, bundle["labels"], text_features, positions, args.image_root)
        loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=False, num_workers=args.workers, pin_memory=True)
        image, text, rows = encode(model, loader, device, stream)
        require(np.array_equal(rows, bundle["split"][subset]), "评价编码行号顺序错误")
        codes[subset] = (image, text, rows)
        print(f"Encoded {subset}: {len(rows)}", flush=True)
    qi, qt, qr = codes["query"]
    gi, gt, gr = codes["gallery"]
    ql, gl = bundle["labels"][qr], bundle["labels"][gr]
    results, rankings = {}, {}
    for direction, q, g in (("I2T", qi, gt), ("T2I", qt, gi)):
        # 固定64区域时，距离=(M*bits-dot)/2；降序内积与升序距离严格等价。
        gpu_gallery = torch.as_tensor(g, dtype=torch.float32, device=device)
        def scores(start, end):
            with torch.inference_mode():
                return (torch.as_tensor(q[start:end], dtype=torch.float32, device=device) @ gpu_gallery.T).cpu().numpy()
        metric, ranking = evaluate_direction(q, g, ql, gl, bundle["split"]["seen_columns"],
                                             bundle["split"]["unseen_columns"], args.topk, args.protocol, scores)
        results[direction], rankings[direction] = metric, ranking
        del gpu_gallery
    evaluation = {"mode": args.protocol, "topk": args.topk, "score": "sum_region_hamming_v1",
                  "relevance": "label_overlap_by_semantics" if args.protocol == "unified" else "any_task_label_overlap_within_domain",
                  "ap_denominator": "all relevant gallery items" if args.topk == 0 else "min(total relevant gallery items, topk)",
                  "ties": "ascending fixed global gallery row_index", "zero_positive_ap": 0,
                  "stream": stream, "multiple_captions": "all records encoded independently then image-level mean"}
    out = args.output or args.checkpoint.parent / f"eval_{args.protocol}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / "metrics.json", {"signature": signature, "evaluation": evaluation, "results": results,
              "checkpoint_sha256": digest(args.checkpoint), "query_count": len(qr), "gallery_count": len(gr)})
    np.savez_compressed(out / "codes_and_ranks.npz", query_rows=qr, gallery_rows=gr,
                        query_image_code_sums=qi, query_text_codes=qt, gallery_image_code_sums=gi,
                        gallery_text_codes=gt, I2T_top50_positions=rankings["I2T"], T2I_top50_positions=rankings["T2I"])
    print(f"Completed evaluation: {out}", flush=True)


if __name__ == "__main__":
    main()
