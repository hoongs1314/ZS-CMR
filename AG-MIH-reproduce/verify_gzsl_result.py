"""只读复核单折完整训练与统一库 MAP@50；计算在指定 CUDA 上执行。"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from agmih.gzsl_protocol import digest, load_protocol, read_json, save_json


def verify(suite, dataset, fold, device):
    manifest = read_json(suite / "run_manifest.json")
    stages = [s for s in manifest["steps"] if s["dataset"] == dataset and s["fold"] == fold]
    assert len(stages) == 2 and all(s["status"] == "completed" and s["exit_code"] == 0 for s in stages)
    directory = suite / dataset / f"fold_{fold}"
    run = read_json(directory / "run.json")
    cfg = manifest["config"]
    assert run["requested_config"] == cfg
    assert run["status"] == "completed" and run["model_parameters_finite"] and run["frozen_tta_unchanged"]
    rows = [json.loads(line) for line in (directory / "train.jsonl").read_text().splitlines()]
    phases = [("attributes", cfg["pretrain_epochs"]), ("alignment", cfg["alignment_epochs"]), ("joint", cfg["joint_epochs"])]
    expected = [phase for phase, count in phases for _ in range(count)]
    assert [row["phase"] for row in rows] == expected
    assert [row["epoch"] for row in rows] == list(range(1, len(expected) + 1))
    assert run["executed_epochs"] == len(expected)
    assert all(row["samples"] == 5000 and row["steps"] == (5000 + cfg["batch_size"] - 1) // cfg["batch_size"] for row in rows)
    assert all(np.isfinite(v) for row in rows for v in row.values() if isinstance(v, (int, float)))
    bundle = load_protocol(dataset, Path(manifest["paths"]["datasets"][dataset]["splits"]), fold)
    report_path = directory / "evaluation/metrics.json"
    report = read_json(report_path)
    assert report["signature"]["split_sha256"] == bundle["sha256"] == run["split_sha256"]
    for key in ("dataset", "fold", "training_seed", "requested_config", "adaptation", "feature_signature"):
        assert report["signature"][key] == run[key], key
    evaluation = report["evaluation"]
    assert evaluation["mode"] == "unified" and evaluation["topk"] == 50 and evaluation["stream"] == cfg["refinements"]
    assert digest(directory / "last.pt") == report["checkpoint_sha256"]
    archive_path = directory / "evaluation/codes_and_ranks.npz"
    with np.load(archive_path, allow_pickle=False) as archive:
        z = {key: archive[key] for key in archive.files}
    qr, gr = z["query_rows"], z["gallery_rows"]
    assert np.array_equal(qr, bundle["split"]["query"]) and np.array_equal(gr, bundle["split"]["gallery"])
    assert np.all(np.diff(gr) > 0)  # 保存排名的并列分数规则为全局行号升序。
    assert len(qr) == report["query_count"] == 4000 and len(gr) == report["gallery_count"]
    for kind, size in (("query", len(qr)), ("gallery", len(gr))):
        image, text = z[kind + "_image_code_sums"], z[kind + "_text_codes"]
        assert image.shape == text.shape == (size, cfg["bits"])
        assert np.isin(text, [-1, 1]).all() and np.isfinite(image).all()
        assert ((image >= -64) & (image <= 64) & (image % 2 == 0)).all()
    labels = bundle["labels"]
    ql = torch.as_tensor(labels[qr], device=device, dtype=torch.float32)
    gl = torch.as_tensor(labels[gr], device=device, dtype=torch.float32)
    seen, unseen = (bundle["split"][key].tolist() for key in ("seen_columns", "unseen_columns"))
    qs, qu = ql[:, seen].bool().any(1), ql[:, unseen].bool().any(1)
    masks = {"overall": torch.ones(len(qr), dtype=torch.bool, device=device), "seen_semantics": qs,
             "unseen_semantics": qu, "pure_seen": qs & ~qu, "pure_unseen": qu & ~qs, "mixed": qs & qu}
    verified = {}
    for direction, qname, gname in (("I2T", "query_image_code_sums", "gallery_text_codes"),
                                    ("T2I", "query_text_codes", "gallery_image_code_sums")):
        q = torch.as_tensor(z[qname], device=device, dtype=torch.float32)
        g = torch.as_tensor(z[gname], device=device, dtype=torch.float32)
        saved = torch.as_tensor(z[direction + "_top50_positions"], device=device, dtype=torch.long)
        assert saved.shape == (4000, 50)
        aps = {key: [] for key in ("overall", "seen_semantics", "unseen_semantics")}
        zeros = {key: [] for key in aps}
        for start in range(0, len(qr), 32):
            end = min(start + 32, len(qr))
            # 使用 CUDA 稳定排序独立复核原 NumPy 排序，逐条比对全部排名。
            ranks = torch.argsort(q[start:end] @ g.T, dim=1, descending=True, stable=True)[:, :50]
            assert torch.equal(ranks, saved[start:end]), (direction, start, "排名不一致")
            for key, cols in (("overall", list(range(labels.shape[1]))), ("seen_semantics", seen), ("unseen_semantics", unseen)):
                relevant = ql[start:end][:, cols] @ gl[:, cols].T > 0
                total = relevant.sum(1)
                hits = relevant.gather(1, ranks).double()
                ap = ((hits.cumsum(1) / torch.arange(1, 51, device=device)) * hits).sum(1) / total.clamp(min=1, max=50)
                aps[key].append(ap)
                zeros[key].append(total == 0)
        aps, zeros = ({key: torch.cat(values) for key, values in obj.items()} for obj in (aps, zeros))
        maximum = 0.0
        for key, mask in masks.items():
            source = key if key in aps else "overall"
            count, expected_metric = int(mask.sum()), report["results"][direction][key]
            assert count == expected_metric["queries"]
            assert int(zeros[source][mask].sum()) == expected_metric["zero_positive_queries"]
            if count:
                value = aps[source][mask].mean().item()
                error = abs(value - expected_metric["map"])
                assert 0 <= value <= 1 and error < 1e-12, (direction, key, error)
                maximum = max(maximum, error)
            else:
                assert expected_metric["map"] is None
        a, b = (report["results"][direction][key]["map"] for key in ("seen_semantics", "unseen_semantics"))
        assert abs((2*a*b/(a+b) if a+b else 0.0) - report["results"][direction]["harmonic_mean"]) < 1e-12
        verified[direction] = {"all_4000_top50_rankings_exact": True, "maximum_map_error": maximum}
    return {"passed": True, "dataset": dataset, "fold": fold, "device": str(device),
            "completed_epochs": len(rows), "training_integrity": True, "rows_and_codes_valid": True,
            "checkpoint_hash_matches": True, "metric_verification": verified,
            "metrics_sha256": digest(report_path), "codes_and_ranks_sha256": digest(archive_path),
            "verifier_sha256": digest(Path(__file__)), "results": report["results"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--dataset", choices=("mirflickr", "coco2017", "nuswide"), required=True)
    parser.add_argument("--fold", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda:0",), default="cuda:0")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    with torch.inference_mode():
        result = verify(args.suite, args.dataset, args.fold, torch.device(args.device))
    save_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
