"""从仓库根目录执行 python -m methods.ours.PuXIMH.run_experiment。"""
import argparse
import copy
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from filelock import FileLock

from evaluation.api import ROOT, evaluate_run, write_json
from methods.papers.PuXIM.training import batch, clip
from methods.papers._shared.paired_training import encode_all
from tools.data_access.checks import validate_checks
from tools.data_access.fixed_splits import validate_directory
from tools.experiments.depro_puxim.data import Corpus, digest
from tools.runtime.config import DATASETS, settings, folds_for, MANIFEST_ID
from .model import BASELINE, LOSS_WEIGHTS
from .quantization import BITS, ITQ_STEPS, KMEANS_STEPS
from .scoring import score
from .summary import summarize
from .training import WARMUP_EPOCHS, fit, save_model

SEEDS = (2026,)
CHECKPOINTS = (10, 20, 40)
VERSION = "PuXIMH-full-v2"
CLIP_SHA = "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def commit_json(path, value):
    temp = path.with_suffix(".partial")
    write_json(temp, value)
    os.replace(temp, path)


@contextmanager
def result_directory(path, create=True):
    # 同一目录内一次提交完整输出；读取者或恢复任务只会看到已经完成的结果。
    with TemporaryDirectory(dir=path.parent, prefix="." + path.name + "_") as tmp:
        result = Path(tmp) / path.name
        if create:
            result.mkdir()
        yield result
        os.replace(result, path)


def feature_arrays(path):
    return {m: np.load(path / (m + ".npy"), mmap_mode="r") for m in ("image", "text")}


def inner_selection(c, inner, output, weights, device, identity):
    choice = output / "selection.json"
    if choice.exists():
        return read(choice)["selected_epoch"]
    small = copy.copy(c)
    check, gallery = inner["inner_query_all"], inner["inner_gallery"]
    small.train = inner["inner_train"]
    small.seen = inner["inner_seen_columns"]
    held = inner["heldout_columns"]
    small.rows = np.union1d(check, gallery)
    folder = output / "inner"
    folder.mkdir(exist_ok=True)

    def validate(epoch, model):
        path = folder / str(epoch)
        if epoch not in CHECKPOINTS or path.exists():
            return
        with result_directory(path) as temp:
            encode_all(model, small, clip.tokenize, temp, device)
            metrics = score(model.heads["32"], feature_arrays(temp), small.rows, check, gallery, c.labels,
                            small.seen, held, device, temp / "adc")
            # 主指标只统计带暂留标签的 inner_query；完整 check 同时提供已见语义并列决胜。
            if any(v["unseen_semantics"]["queries"] != len(inner["inner_query"]) for v in metrics.values()):
                raise ValueError("选轮查询数与固定名单不符")

    state = fit(small, weights, device, 2026, max(CHECKPOINTS), folder, validate, dict(identity, stage="inner"))
    candidates = []
    for epoch in CHECKPOINTS:
        scores = read(folder / str(epoch) / "adc" / "directions.json")
        candidates.append(dict(epoch=epoch, unseen_map=np.mean([v["unseen_semantics"]["map_all"] for v in scores.values()]).item(),
                               seen_map=np.mean([v["seen_semantics"]["map_all"] for v in scores.values()]).item()))
    best = max(candidates, key=lambda x: (x["unseen_map"], x["seen_map"], -x["epoch"]))
    commit_json(choice, dict(primary="32-bit PQ-ADC", candidates=candidates, selected_epoch=best["epoch"]))
    state.unlink(missing_ok=True)
    return best["epoch"]


def formal(c, check, output, weights, device, epochs, seed, identity):
    if (output / "complete.json").is_file():
        return

    def final(epoch, model):
        if epoch != epochs:
            return
        model.eval()
        if not (output / "model.pt").exists():
            save_model(model, output / "model.pt")
        encoded = output / "embeddings"
        if not encoded.exists():
            with result_directory(encoded) as temp:
                encode_all(model, c, clip.tokenize, temp, device)
        features = feature_arrays(encoded)
        if not np.array_equal(np.load(encoded / "rows.npy"), c.rows):
            raise ValueError("正式编码行号与固定名单不符")
        continuous = output / "continuous"
        if not continuous.exists():
            with result_directory(continuous, create=False) as temp:
                evaluate_run(encoded, c.splits, c.dataset, c.fold, identity.get("method", VERSION), temp, device, seed, identity)
        for bits in BITS:
            path = output / f"bits{bits}"
            if path.exists():
                continue
            with result_directory(path) as temp:
                score(model.heads[str(bits)], features, c.rows, c.query, c.gallery, c.labels, c.seen, c.unseen,
                      device, temp / "adc", check, c.train)

    state = fit(c, weights, device, seed, epochs, output, final, identity)
    commit_json(output / "complete.json", dict(identity, epochs=epochs, model_sha256=digest(output / "model.pt")))
    state.unlink(missing_ok=True)


def run_fold(dataset, fold, seeds, root, weights):
    device = f"cuda:{torch.cuda.current_device()}"
    output = root / dataset / f"fold{fold}"
    output.mkdir(parents=True, exist_ok=True)
    print("FOLD", dataset, fold, device, flush=True)
    c = Corpus(dataset, fold)
    validate_directory(dataset, c.splits)
    check_file = settings()["checks"] / dataset / f"fold_{fold}.npz"
    inner = validate_checks(dataset, fold, c.labels, c.split, check_file)
    inputs = {"outer": c.provenance(), "inner_sha256": digest(check_file)}
    input_file = output / "inputs.json"
    if input_file.exists() and read(input_file) != inputs:
        raise ValueError("恢复时数据签名发生变化")
    commit_json(input_file, inputs)
    identity = dict(config=digest(root / "config.json"), inputs=digest(input_file), dataset=dataset, fold=fold)
    cfg = read(root / "config.json")
    if cfg["method"] == BASELINE:
        identity["method"] = BASELINE
        reference = Path(cfg["epoch_reference"]) / dataset / f"fold{fold}"
        if read(reference / "inputs.json") != inputs:
            raise ValueError("参照运行与本折数据签名不符")
        epochs = cfg["matched_epochs"][dataset][str(fold)]
        commit_json(output / "selection.json", dict(selected_epoch=epochs, source="matched_full_model",
                                                     reference=str(reference / "selection.json")))
    else:
        epochs = inner_selection(c, inner, output, weights, device, identity)
    for seed in seeds:
        formal(c, c.split, output / f"seed{seed}", weights, device, epochs, seed,
               dict(identity, stage="formal", seed=seed))


def use_device(device):
    torch.cuda.set_device(device)
    torch.set_num_threads(settings()["threads"])
    if not torch.cuda.is_bf16_supported():
        raise ValueError("实验需要支持 bf16 的 CUDA 设备")


def initialize_worker(devices):
    use_device(devices.get())


def configuration(args):
    folders = ("methods/ours/PuXIMH", "evaluation", "tools/quantization", "tools/experiments/pq",
               "tools/experiments/posthoc", "methods/papers/PuXIM", "methods/papers/_shared",
               "tools/experiments/depro_puxim", "tools/data_access", "tools/runtime")
    return dict(method=VERSION, protocol="v2", manifest_id=MANIFEST_ID, datasets=args.datasets, folds={d:list(folds_for(d,args.folds)) for d in args.datasets}, seeds=args.seeds, bits=list(BITS),
                inner_checkpoints=list(CHECKPOINTS), inner_seed=2026, inner_selection="32-bit PQ-ADC",
                warmup_epochs=WARMUP_EPOCHS, itq_init_steps=ITQ_STEPS, kmeans_init_steps=KMEANS_STEPS,
                batch_pairs=batch, student_lr=1e-5, new_modules_lr=1e-4, weight_decay=.001, losses=LOSS_WEIGHTS,
                pq_centroids=256, pq_block_width=8, pq_temperature=2., primary="PQ-ADC",
                comparisons=["PQ-ADC", "continuous_cosine"], representation_layout="bits_subdirs", torch=str(torch.__version__),
                guide=digest(ROOT / "零样本跨模态检索固定实验指导方案.md"), weights=CLIP_SHA,
                code={str(p.relative_to(ROOT).as_posix()): digest(p)
                      for folder in folders for p in sorted((ROOT / folder).rglob("*.py"))})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    gpu = p.add_mutually_exclusive_group()
    gpu.add_argument("--device", help="单进程 CUDA 设备")
    gpu.add_argument("--devices", nargs="+", help="每个设备独立训练一折，例如 cuda:0 cuda:1")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=["mirflickr", "coco2017", "nuswide"])
    p.add_argument("--folds", nargs="+", type=int, choices=(1,2,3,4), default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--resume", action="store_true", help="按同一配置、数据和代码签名续跑")
    p.add_argument("--paired-baseline-reference", type=Path, metavar="FULL_RUN",
                   help="基础 PuXIM + 哈希/PQ；沿用指定完整模型各折内层选定轮数")
    args = p.parse_args()
    selected = args.devices or [args.device or settings()["device"]]
    devices = [torch.device(d) for d in selected]
    if any(d.type != "cuda" for d in devices):
        p.error("指定 cuda:N 设备")
    if not torch.cuda.is_available():
        p.error("PyTorch 未检测到 CUDA")
    devices = [f"cuda:{d.index if d.index is not None else torch.cuda.current_device()}" for d in devices]
    for values in (args.datasets, args.folds or [], args.seeds, devices):
        if len(values) != len(set(values)):
            p.error("数据集、折、种子和设备各自应唯一")
    if any(seed < 0 or seed >= 2**32 for seed in args.seeds):
        p.error("训练种子须在 uint32 范围内")
    if any(torch.device(d).index >= torch.cuda.device_count() for d in devices):
        p.error("所选 GPU 不可用")
    weights = settings()["clip"]
    if digest(weights) != CLIP_SHA:
        raise ValueError("CLIP ViT-B/16 权重签名不符")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=args.resume)
    with FileLock(str(root / ".run.lock"), timeout=0):
        config = configuration(args)
        if args.paired_baseline_reference:
            ref = args.paired_baseline_reference.resolve()
            original = read(ref / "config.json")
            if original["method"] != VERSION or original["weights"] != config["weights"] or original["guide"] != config["guide"]:
                raise ValueError("完整模型参照或指南不匹配")
            epochs = {}
            for ds in args.datasets:
                epochs[ds] = {}
                for fold in folds_for(ds,args.folds):
                    folder = ref / ds / f"fold{fold}"
                    epoch = read(folder / "selection.json")["selected_epoch"]
                    if epoch not in CHECKPOINTS or any(read(folder / f"seed{s}" / "complete.json")["epochs"] != epoch for s in args.seeds):
                        raise ValueError("参照模型训练轮数不匹配")
                    epochs[ds][str(fold)] = epoch
            config.update(method=BASELINE, epoch_reference=str(ref), matched_epochs=epochs,
                          reference_config_sha256=digest(ref / "config.json"), inner_selection="reuse matched epochs",
                          inner_checkpoints=[], inner_seed=None, training_supervision="T2I paired random disjoint negative",
                          losses={k:v for k,v in LOSS_WEIGHTS.items() if k != "semantic"})
        path = root / "config.json"
        if args.resume:
            if not path.exists() or read(path) != config:
                raise ValueError("恢复时实验配置、代码或指南签名不符")
        else:
            commit_json(path, config)
        if len(devices) == 1:
            use_device(devices[0])
            for dataset in args.datasets:
                for fold in folds_for(dataset,args.folds):
                    run_fold(dataset, fold, args.seeds, root, weights)
        else:
            ctx = mp.get_context("spawn")
            names = ctx.Queue()
            for device in devices:
                names.put(device)
            with ProcessPoolExecutor(len(devices), mp_context=ctx, initializer=initialize_worker, initargs=(names,)) as pool:
                for dataset in args.datasets:
                    jobs = [pool.submit(run_fold, dataset, fold, args.seeds, root, weights) for fold in folds_for(dataset,args.folds)]
                    for job in jobs:
                        job.result()
                    summarize(root, [dataset], args.folds, args.seeds, target=root / dataset / "summary.json")
        summarize(root, args.datasets, args.folds, args.seeds)
    print("COMPLETE", root, flush=True)


if __name__ == "__main__":
    main()
