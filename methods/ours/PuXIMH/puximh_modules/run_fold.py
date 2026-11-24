"""在与 3090 配对基准相同的训练配置下，验证一个独立模块的一折。"""
import argparse
import copy
import json
import math
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from filelock import FileLock

from evaluation.api import ROOT, evaluate_run
from methods.ours.PuXIMH.model import BASELINE, LOSS_WEIGHTS
from methods.ours.PuXIMH.quantization import BITS
from methods.ours.PuXIMH.run_experiment import (
    CLIP_SHA, commit_json, feature_arrays, read, result_directory, use_device,
)
from methods.ours.PuXIMH.scoring import score
from methods.ours.PuXIMH.training import save_model, verify_gradients
from methods.papers.PuXIM.training import batch, clip, sample_rows
from methods.papers._shared.paired_training import encode_all, seed_all
from tools.data_access.checks import validate_checks
from tools.data_access.fixed_splits import validate_directory
from tools.experiments.depro_puxim.data import Corpus, digest
from tools.experiments.depro_puxim.recovery import restore_recovery, save_recovery
from tools.runtime.config import DATASETS, settings

SEED = 2024
VARIANTS = ("bidir", "soft", "patch", "adapter", "siglip_adapter")


def make_model(variant, weights, classes, device):
    if variant in ("bidir", "soft", "patch"):
        from .supervision import build_supervision
        return build_supervision(variant, weights, classes, device)
    from .adapters import build_adapter
    return build_adapter(variant, weights, classes, device)


def source_files(variant):
    folder = Path(__file__).resolve().parent
    extra = {
        "adapter": ["adapters.py"],
        "siglip_adapter": ["adapters.py", "siglip_adapter.py", "siglip_tokenizer.py"],
    }.get(variant, ["supervision.py"])
    return {name: digest(folder / name) for name in ["run_fold.py", *extra]}


def initialization(corpus, args, weights):
    reference = args.paired / args.dataset / f"fold{args.fold}"
    check_file = settings()["checks"] / args.dataset / f"fold_{args.fold}.npz"
    validate_directory(args.dataset, corpus.splits)
    inner = validate_checks(args.dataset, args.fold, corpus.labels, corpus.split, check_file)
    inputs = {"outer": corpus.provenance(), "inner_sha256": digest(check_file)}
    if read(reference / "inputs.json") != inputs:
        raise ValueError("本折数据、正式名单或内层检查名单与配对基准不同")
    config_file = args.paired / "config.json"
    cfg = read(config_file)
    guide = digest(ROOT / "零样本跨模态检索固定实验指导方案.md")
    if cfg["method"] != BASELINE or cfg["guide"] != guide or cfg["weights"] != digest(weights) or cfg["weights"] != CLIP_SHA:
        raise ValueError("配对基准、指南或原始 CLIP 权重不匹配")
    same_files = ("methods/ours/PuXIMH/model.py", "methods/ours/PuXIMH/quantization.py",
                  "methods/ours/PuXIMH/scoring.py", "methods/papers/PuXIM/model_ml.py",
                  "methods/papers/PuXIM/training.py", "methods/papers/_shared/paired_training.py",
                  "tools/experiments/depro_puxim/data.py", "tools/experiments/pq/evaluate.py",
                  "tools/experiments/posthoc/itq.py")
    code = {k: digest(ROOT / k) for k in cfg["code"]
            if k in same_files or k.startswith(("evaluation/", "tools/quantization/"))}
    for name in same_files:
        if name not in code:
            raise ValueError(f"参照缺少模块签名 {name}")
    if any(cfg["code"][k] != checksum for k, checksum in code.items()):
        raise ValueError("配对基准与当前实现的训练/评分依赖不同: " + str([k for k,v in code.items() if cfg["code"][k] != v]))
    selection = read(reference / "selection.json")
    epoch = int(selection["selected_epoch"])
    done = read(reference / f"seed{SEED}/complete.json")
    if done["epochs"] != epoch or done["config"] != digest(config_file) or done["inputs"] != digest(reference / "inputs.json"):
        raise ValueError("配对基准训练轮数或运行来源不一致")
    identity = dict(variant=args.variant, seed=SEED, dataset=args.dataset, fold=args.fold, epochs=epoch,
                    reference=str(reference), reference_config_sha256=digest(config_file),
                    selection=selection, input_sha256=digest(reference / "inputs.json"), guide_sha256=guide,
                    clip_sha256=CLIP_SHA, base_code=code, experiment_code=source_files(args.variant),
                    batch_pairs=batch, training_heads=list(BITS), evaluation_bits=32,
                    losses=dict(LOSS_WEIGHTS), torch=str(torch.__version__),
                    paired_baseline_weights_sha256=done["model_sha256"])
    if args.variant == "siglip_adapter":
        sigdir = Path(os.environ["PUXIMH_SIGLIP2_DIR"])
        identity["siglip_weights"] = {f.name: digest(f) for f in sorted(sigdir.iterdir()) if f.is_file() and not f.name.startswith(".")}
    return identity, inner["check"]


def calibrate(model, corpus, tokenize, out, device):
    subset = copy.copy(corpus)
    subset.rows = np.sort(corpus.train)
    with TemporaryDirectory(dir=out, prefix="calibrate_") as tmp:
        folder = Path(tmp)
        encode_all(model, subset, tokenize, folder, device)
        if not np.array_equal(np.load(folder / "rows.npy"), subset.rows):
            raise ValueError("校准样本行号错误")
        from evaluation.feature_io import normalize
        image = normalize(np.load(folder / "image.npy"))
        text = normalize(np.load(folder / "text.npy"))
        heads = {bits: head.calibrate(image, text, SEED) for bits, head in model.heads.items()}
    np.save(out / "calibration_rows.npy", subset.rows)
    commit_json(out / "calibration.json", dict(seed=SEED, heads=heads, train_pairs=len(subset.rows),
                fit_rows_sha256=digest(out / "calibration_rows.npy")))


def train(model, corpus, tokenize, identity, out, device):
    recovery = out / "recovery.pt"
    ready = out / "trained.json"
    weights = out / "model.pt"
    if ready.exists():
        if read(ready)["sha256"] != digest(weights):
            raise ValueError("正式模型权重签名不符")
        missing, unexpected = model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=False)
        if unexpected or any(not name.startswith("teacher.") for name in missing):
            raise ValueError("模型恢复缺少学生权重")
        return
    optimizer = model.optimizer()
    rng = np.random.default_rng(SEED)
    first = restore_recovery(recovery, model, optimizer, None, rng, identity, device) if recovery.exists() else 1
    log_path = out / "training.jsonl"
    if log_path.exists():
        records = []
        for line in log_path.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                break
            if item["epoch"] < first:
                records.append(line)
        log_path.write_text("".join(line + "\n" for line in records), encoding="utf-8")
    with log_path.open("a", encoding="utf-8") as log:
        for epoch in range(first, identity["epochs"] + 1):
            model.train()
            started = time.monotonic()
            joint = epoch > 1
            total = {}
            steps = math.ceil(len(corpus.train) / batch)
            for step in range(steps):
                rows = sample_rows(corpus, rng)
                image, tokens, labels = corpus.batch(rows, tokenize, device, train=True, rng=rng)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, terms = model.loss(image, tokens, labels, torch.as_tensor(rows, device=device), joint=joint)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"非有限损失 {epoch=} {step=}")
                loss.backward()
                if step == 0 and epoch in (1, 2):
                    if hasattr(model, "verify_step"):
                        model.verify_step(joint)
                    else:
                        verify_gradients(model, joint)
                    print("GRADIENTS_OK", epoch, flush=True)
                optimizer.step()
                for name, value in dict(terms, total=loss.detach()).items():
                    total[name] = total.get(name, 0.) + value.float()
            if epoch == 1:
                calibrate(model, corpus, tokenize, out, device)
            record = dict(epoch=epoch, phase="joint" if joint else "warmup",
                          losses={k: v.item() / steps for k, v in total.items()},
                          seconds=time.monotonic() - started)
            print(json.dumps(record), file=log, flush=True)
            print("EPOCH", epoch, round(record["losses"]["total"], 6), flush=True)
            if epoch == 1 or epoch % 5 == 0 or epoch == identity["epochs"]:
                save_recovery(recovery, model, optimizer, None, rng, epoch + 1, identity, device)
    save_model(model, weights)
    commit_json(ready, {"sha256": digest(weights), "epochs": identity["epochs"]})
    recovery.unlink(missing_ok=True)


def run(args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out / ".fold.lock"), timeout=0):
        use_device(torch.device(args.device))
        corpus = Corpus(args.dataset, args.fold)
        weights = settings()["clip"]
        identity, check = initialization(corpus, args, weights)
        config = out / "config.json"
        if config.exists() and read(config) != identity:
            raise ValueError("本目录已有其他实验配置")
        commit_json(config, identity)
        if (out / "complete.json").is_file():
            if read(out / "complete.json")["config_sha256"] != digest(config):
                raise ValueError("已有完成记录来源不符")
            return
        seed_all(SEED)
        model = make_model(args.variant, weights, [corpus.classes[j] for j in corpus.seen], args.device)
        tokenize = getattr(model, "tokenize", clip.tokenize)
        train(model, corpus, tokenize, identity, out, args.device)
        model.eval()
        encoded = out / "embeddings"
        if not encoded.is_dir():
            with result_directory(encoded) as tmp:
                encode_all(model, corpus, tokenize, tmp, args.device)
        if not np.array_equal(np.load(encoded / "rows.npy"), corpus.rows):
            raise ValueError("正式检索行号错误")
        continuous = out / "continuous"
        if not continuous.is_dir():
            with result_directory(continuous, create=False) as tmp:
                evaluate_run(encoded, corpus.splits, corpus.dataset, corpus.fold, args.variant,
                             tmp, args.device, SEED, identity)
        if not read(continuous / "results.json")["complete"]:
            raise ValueError("连续评价不完整")
        compact = out / "bits32"
        if not compact.is_dir():
            with result_directory(compact) as tmp:
                score(model.heads["32"], feature_arrays(encoded), corpus.rows, corpus.query, corpus.gallery,
                      corpus.labels, corpus.seen, corpus.unseen, args.device, tmp / "adc", check, corpus.train)
        if not read(compact / "adc" / "representation.json")["complete"]:
            raise ValueError("32 bit ADC 未完成")
        commit_json(out / "complete.json", dict(complete=True, config_sha256=digest(config),
                    model_sha256=read(out / "trained.json")["sha256"], epochs=identity["epochs"]))
        print("COMPLETE", args.variant, args.dataset, args.fold, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--fold", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    run(parser.parse_args())
