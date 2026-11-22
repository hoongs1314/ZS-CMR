"""从仓库根目录运行 python -m methods.ours.PuXIMH.run_experiment。"""
import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch

from evaluation.api import ROOT, evaluate_run, write_json
from methods.papers.PuXIM.training import batch, sample_rows, clip
from methods.papers._shared.paired_training import encode_all, seed_all
from tools.data_access.fixed_splits import validate_directory
from tools.data_access.checks import validate_checks
from tools.experiments.depro_puxim.data import Corpus, digest
from tools.runtime.config import DATASETS, settings
from .model import PuXIMH
from .quantization import BITS
from .scoring import score

SEEDS = (2024, 2025, 2026)
CHECKPOINTS = (10, 20, 40)


def fit(c, weights, device, seed, epochs, output, on_epoch):
    seed_all(seed)
    rng = np.random.default_rng(seed)
    model = PuXIMH(weights, [c.classes[j] for j in c.seen], device).to(device)
    opt = model.optimizer()
    with (output / "training.jsonl").open("x") as log:
        for epoch in range(1, epochs + 1):
            model.train()
            total = 0.
            for step in range(math.ceil(len(c.train) / batch)):
                rows = sample_rows(c, rng)
                image, tokens, y = c.batch(rows, clip.tokenize, device, train=True, rng=rng)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model.loss(image, tokens, y, torch.as_tensor(rows, device=device))
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite loss")
                loss.backward()
                if epoch == 1 and step == 0:
                    for p in (model.student.visual.proj, model.text_to_patch.weight,
                              *(p for h in model.heads.values() for p in (h.books, h.rotation, h.project.weight))):
                        if p.grad is None or not torch.isfinite(p.grad).all() or not p.grad.abs().any():
                            raise ValueError("missing or invalid first-step gradient")
                opt.step()
                total += loss.item()
            print(json.dumps({"epoch": epoch, "mean_loss": total / (step + 1)}), file=log, flush=True)
            on_epoch(epoch, model)


def run_fold(dataset, fold, args, weights):
    out = args.output / dataset / f"fold{fold}"
    out.mkdir(parents=True)
    c = Corpus(dataset, fold)
    validate_directory(dataset, c.splits)
    check_file = settings()["checks"] / dataset / f"fold_{fold}.npz"
    inner = validate_checks(dataset, fold, c.labels, c.split, check_file)
    train, query, gallery, seen, held = [inner[k] for k in
        ("inner_train", "inner_query", "inner_gallery", "inner_seen_columns", "heldout_columns")]
    check = inner["check"]
    assert len(check) == len(np.unique(check)) == 1000 and np.isin(check, c.gallery).all()
    assert not np.intersect1d(check, c.train).size and not c.labels[check][:, c.unseen].any()
    assert np.array_equal(np.sort(c.train), np.sort(gallery))
    assert np.array_equal(np.sort(train), np.sort(gallery[~c.labels[gallery][:, held].any(1)]))
    assert np.array_equal(np.sort(query), np.sort(check[c.labels[check][:, held].any(1)]))
    assert np.array_equal(np.union1d(seen, held), np.sort(c.seen)) and not np.intersect1d(seen, held).size
    write_json(out / "inputs.json", {"outer": c.provenance(), "inner_sha256": digest(check_file)})
    small = copy.copy(c)
    small.train, small.seen, small.rows = train, seen, np.union1d(check, gallery)
    inner_out = out / "inner"
    inner_out.mkdir()
    choices = []

    def validate(epoch, model):
        if epoch not in CHECKPOINTS:
            return
        path = inner_out / str(epoch)
        path.mkdir()
        encode_all(model, small, clip.tokenize, path, args.device)
        f = {m: np.load(path / (m + ".npy"), mmap_mode="r") for m in ("image", "text")}
        result = score(model.heads["32"], f, small.rows, check, gallery, c.labels, seen, held, args.device, path / "adc")
        unseen_map = sum(v["unseen_semantics"]["map_all"] for v in result.values()) / 2
        seen_map = sum(v["seen_semantics"]["map_all"] for v in result.values()) / 2
        choices.append((unseen_map, seen_map, epoch))

    fit(small, weights, args.device, 2024, max(CHECKPOINTS), inner_out, validate)
    chosen = max(choices, key=lambda v: (v[0], v[1], -v[2]))[2]
    write_json(out / "selection.json", {"candidates": choices, "selected_epoch": chosen})
    for seed in args.seeds:
        dest = out / f"seed{seed}"
        dest.mkdir()

        def final(epoch, model):
            if epoch != chosen:
                return
            state = {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("teacher.")}
            torch.save(state, dest / "model.pt")
            encode_all(model, c, clip.tokenize, dest, args.device)
            evaluate_run(dest, c.splits, dataset, fold, "PuXIMH", dest / "continuous", args.device, seed)
            f = {m: np.load(dest / (m + ".npy"), mmap_mode="r") for m in ("image", "text")}
            for bits in BITS:
                score(model.heads[str(bits)], f, c.rows, c.query, c.gallery, c.labels, c.seen, c.unseen,
                      args.device, dest / f"adc{bits}", check, c.train)
        fit(c, weights, args.device, seed, chosen, dest, final)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default=settings()["device"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    p.add_argument("--folds", nargs="+", type=int, choices=(1, 2, 3), default=[1, 2, 3])
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    args = p.parse_args()
    for name in ("datasets", "folds", "seeds"):
        values = getattr(args, name)
        if len(values) != len(set(values)): p.error(name + " 有重复项")
    if any(seed < 0 for seed in args.seeds): p.error("训练种子不得为负")
    weights = settings()["clip"]
    if digest(weights) != "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f":
        raise ValueError("CLIP ViT-B/16 权重签名不符")
    torch.cuda.set_device(args.device)
    if not torch.cuda.is_bf16_supported():
        raise ValueError("实验需要支持 bf16 的 CUDA 环境")
    here = Path(__file__).resolve().parent
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "config.json", {"method": "PuXIMH", "seeds": args.seeds, "datasets": args.datasets, "folds": args.folds, "bits": BITS,
        "retrieval_protocol": "pq_adc", "comparison_group": "PQ-ADC",
        "hamming_main_table_eligible": False,
        "epochs": CHECKPOINTS, "inner_selection_bits": 32, "device": args.device, "torch": str(torch.__version__),
        "guide": digest(ROOT / "零样本跨模态检索固定实验指导方案.md"), "weights": digest(weights),
        "code": {str(f.relative_to(ROOT)): digest(f) for folder in (here, ROOT / "evaluation", ROOT / "tools/quantization",
            ROOT / "tools/experiments/pq", ROOT / "methods/papers/PuXIM", ROOT / "methods/papers/_shared",
            ROOT / "tools/experiments/depro_puxim", ROOT / "tools/data_access") for f in folder.rglob("*.py")}})
    for dataset in args.datasets:
        for fold in args.folds:
            run_fold(dataset, fold, args, weights)
    from .summary import summarize
    summarize(args.output, args.datasets, args.folds, args.seeds)


if __name__ == "__main__":
    main()
