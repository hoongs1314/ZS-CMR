"""固定配对版图文骨干的 32 bit ADC 对照，从模块工作目录运行。"""
import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from filelock import FileLock
from torch import nn

from evaluation.feature_io import ROOT, fixed_split, normalize, positions, sha, write_json
from methods.ours.PuXIMH.quantization import DeepITQPQ
from tools.data_access.checks import validate_checks
from tools.data_access.fixed_splits import array_sha, validate_directory
from tools.experiments.posthoc.itq import ITQHash
from tools.experiments.pq.evaluate import evaluate_adc
from tools.quantization import ProductQuantizer
from tools.runtime.config import DATASETS, dataset_paths, settings

SEED = 2024
PAIRED = "PuXIM-ML-hash-pq-paired"
TEMPERATURE = .07
DIRECTIONS = (("I2T", "image", "text"), ("T2I", "text", "image"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def commit(path, value):
    temp = path.with_suffix(".partial")
    write_json(temp, value)
    os.replace(temp, path)


def require(ok, reason):
    if not ok:
        raise ValueError(str(reason))


class FourBlockHead(DeepITQPQ):
    def __init__(self, dim):
        super().__init__(dim)
        self.books = nn.Parameter(torch.zeros(4, 256, dim // 4))

    @torch.no_grad()
    def initialize(self, image, text):
        itq = ITQHash(self.bits, iterations=10, seed=SEED).fit(image, text)
        self.mean.copy_(torch.as_tensor(itq.mean))
        self.pca.copy_(torch.as_tensor(itq.pc))
        self.initial_rotation.copy_(torch.as_tensor(itq.rotation))
        features = torch.from_numpy(np.concatenate([image, text])).to(self.mean.device)
        z = self(features)
        self.scale.copy_(z.square().mean().rsqrt())
        blocks = (z * self.scale).reshape(len(z), 4, -1).cpu()
        generator = torch.Generator().manual_seed(SEED)
        # 和原校准相同的十步 Lloyd 更新，子空间数固定为四。
        for m, samples in enumerate(blocks.unbind(1)):
            samples = samples.contiguous()
            centers = samples[torch.randperm(len(samples), generator=generator)[:256]]
            for _ in range(10):
                error, index = torch.cdist(samples, centers).min(1)
                count = torch.bincount(index, minlength=256)
                centers = torch.zeros_like(centers).index_add_(0, index, samples) / count.clamp_min(1)[:, None]
                empty = count == 0
                if empty.any():
                    centers[empty] = samples[error.topk(int(empty.sum())).indices]
            self.books[m].copy_(centers)

    def quantize(self, z):
        blocks = z.reshape(len(z), 4, -1)
        distances = (blocks[:, :, None] - self.books).square().sum(-1)
        soft = (-distances / 2).softmax(-1)
        hard = F.one_hot(distances.argmin(-1), 256).to(soft)
        return torch.einsum("bmk,mkd->bmd", hard + (soft - soft.detach()), self.books).flatten(1)


def rank(scores, neg):
    return (.2 + scores.gather(1, neg[:, None]).flatten() - scores.diag()).relu().mean()


def objective(head, image, text, neg, kd, weights):
    z = head(torch.cat([image, text]))
    rec = head.quantize(z)
    zi, zt = z.chunk(2)
    qi, qt = rec.chunk(2)
    dim = head.bits
    t2i = -torch.cdist(zt, qi).square() / dim
    loss = (weights["adc"] * rank(t2i, neg)
            + weights["vertex"] * (z.abs() - 1).square().mean()
            + weights["pq_mse"] * F.mse_loss(rec, z))
    if kd:
        teacher = (F.normalize(image) @ F.normalize(text).T).detach()
        i2t = -torch.cdist(zi, qt).square() / dim
        for logits, similarity in ((i2t, teacher), (t2i, teacher.T)):
            loss = loss + .5 * F.kl_div((logits / TEMPERATURE).log_softmax(1),
                                        (similarity / TEMPERATURE).softmax(1), reduction="batchmean")
    return loss


def fit(head, train, labels, cfg, epochs, kd, out, device):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    batch = cfg["batch_pairs"]
    x, y = [torch.from_numpy(train[k]).to(device) for k in ("image", "text")]
    # 先随机取锚点，再均匀抽一个无标签交集样本，保持原批采样分布。
    overlap = (labels.astype(np.float32) @ labels.astype(np.float32).T) > 0
    negatives = [np.flatnonzero(~row) for row in overlap]
    require(all(len(a) for a in negatives), "训练样本缺少标签无交集候选")
    opt = torch.optim.Adam(head.parameters(), lr=cfg["new_modules_lr"], weight_decay=cfg["weight_decay"])
    for epoch in range(epochs):
        values = []
        for step in range(math.ceil(len(x) / batch)):
            anchors = rng.integers(len(x), size=batch // 2)
            ids = np.column_stack((anchors, [rng.choice(negatives[j]) for j in anchors])).ravel()
            eligible = torch.as_tensor(~overlap[np.ix_(ids, ids)], device=device)
            neg = torch.multinomial(eligible.float(), 1).flatten()
            loss = objective(head, x[ids], y[ids], neg, kd, cfg["losses"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if step == 0:
                for p in (head.rotation, head.books):
                    require(torch.isfinite(p.grad).all() and p.grad.abs().any(), "无有效量化梯度")
            opt.step()
            values.append(loss.detach())
        mean = torch.stack(values).mean().item()
        require(np.isfinite(mean), "非有限训练损失")
        print("EPOCH", out.name, epoch + 1, mean, flush=True)
        with (out / "training.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(dict(epoch=epoch + 1, loss=mean)) + "\n")


def confirm_sources(args):
    root = args.paired.resolve()
    fold = root / args.dataset / f"fold{args.fold}"
    source = fold / "seed2024"
    cfg = read(root / "config.json")
    original = read(source / "complete.json")
    selection = read(fold / "selection.json")
    epoch = cfg["matched_epochs"][args.dataset][str(args.fold)]
    guide = ROOT / "零样本跨模态检索固定实验指导方案.md"
    require(cfg["method"] == PAIRED and original["method"] == PAIRED and
            cfg["training_supervision"] == "T2I paired random disjoint negative", "须使用真实配对版")
    require(original["dataset"] == args.dataset and original["fold"] == args.fold and
            original["seed"] == SEED and original["stage"] == "formal", "配对产物身份不一致")
    require(epoch == original["epochs"] == selection["selected_epoch"] and
            selection["source"] == "matched_full_model", "配对基准轮数不一致")
    require(cfg["guide"] == sha(guide) and original["config"] == sha(root / "config.json") and
            original["inputs"] == sha(fold / "inputs.json") and
            original["model_sha256"] == sha(source / "model.pt"), "模型、指南或运行签名不一致")
    split_dir = dataset_paths(args.dataset)["splits"]
    validate_directory(args.dataset, split_dir)
    labels, split = fixed_split(split_dir, args.dataset, args.fold)
    inputs = read(fold / "inputs.json")
    check = settings()["checks"] / args.dataset / f"fold_{args.fold}.npz"
    require(sha(check) == inputs["inner_sha256"], "原配对运行的检查名单签名不符")
    validate_checks(args.dataset, args.fold, labels, split, check)
    continuous = read(source / "continuous" / "results.json")
    require(continuous["complete"] and continuous["method"] == PAIRED and
            continuous["provenance"] == {k:v for k,v in original.items() if k not in ("model_sha256", "epochs")},
            "原始连续评价与当前模型身份不一致")
    for name in (f"fold_{args.fold}.npz", "labels_task.npy", "classes.json"):
        target = split_dir / name
        require(inputs["outer"]["sha256"][str(target)] == sha(target), target)
    emb = source / "embeddings"
    features = {}
    for name in ("rows", "image", "text"):
        target = emb / (name + ".npy")
        require(continuous["input_sha256"][str(target)] == sha(target), target)
        features[name] = np.load(target, mmap_mode="r")
    rows = features.pop("rows")
    require(np.array_equal(rows, np.sort(split["eligible"])), "全库特征行号不符")
    for values in features.values():
        require(values.shape == (len(rows), 512), "配对特征形状不符")
    require(np.array_equal(np.load(source / "calibration_rows.npy"), np.sort(split["train"])), "配对校准行不符")
    rep = read(source / "bits32" / "adc" / "representation.json")
    require(rep["complete"] and rep["bits"] == 32 and rep["gallery_bytes_per_item"] == 4 and
            rep["ties"] == "exact_score_tie_expectation", "原始 ADC 契约不符")
    return source, cfg, epoch, labels, split, rows, features, continuous


class FloatDistances:
    """复用项目浮点距离评分器，仅更换投影空间的距离函数。"""
    def __init__(self, gallery, device):
        self.gallery = torch.as_tensor(gallery, dtype=torch.float64, device=device)

    def adc(self, q, unused):
        queries = torch.as_tensor(q, dtype=torch.float64, device=self.gallery.device)
        # 不经范数展开，避免消减；完整连续坐标计算精确并列。
        return torch.cdist(queries, self.gallery, compute_mode="donot_use_mm_for_euclid_dist").square()


@torch.inference_mode()
def project(head, data, indices, device, chunk=512):
    values = []
    for offset in range(0, len(indices), chunk):
        x = data[indices[offset:offset + chunk]]
        require(np.isfinite(x).all() and (np.linalg.norm(x, axis=1) > 0).all(), "无效的原始特征")
        values.append(head(torch.from_numpy(x).to(device)).cpu().numpy())
    return np.concatenate(values)


def copy_scores(src, dst, direction, query, gallery):
    p = src / (direction + "_per_query.npz")
    with np.load(p) as a:
        key = "rows" if "rows" in a else "query_rows"
        require(np.array_equal(a[key], query), p)
        if "gallery_rows" in a:
            require(np.array_equal(a["gallery_rows"], gallery), p)
        for scope in ("any", "seen", "unseen"):
            require(a[scope].shape == (len(query), 4) and np.isfinite(a[scope]).all(), p)
    shutil.copyfile(p, dst / p.name)


def evaluate(head, rows, features, labels, split, device, target, source_adc=None):
    query, gallery = split["query"], split["gallery"]
    qi, gi = positions(rows, query), positions(rows, gallery)
    pq = ProductQuantizer(4)
    pq.codebooks = head.books.detach().cpu().numpy().astype(np.float64)
    np.save(target / "codebooks.npy", pq.codebooks)
    if source_adc:
        require(np.array_equal(pq.codebooks, np.load(source_adc / "learned_books.npy")), "原码本不符")
    for kind in ("projection", "adc"):
        (target / kind).mkdir(exist_ok=True)
    results = {}
    for direction, a, b in DIRECTIONS:
        q = project(head, features[a], qi, device, chunk=len(qi))
        g = project(head, features[b], gi, device)
        codes = pq.encode(g, batch_size=128)
        require(codes.dtype == np.uint8 and codes.shape == (len(gi), 4), "候选编码必须为四字节")
        require(any(np.unique(col).size > 1 for col in codes.T), "候选编码全部相同")
        path = target / "adc" / (direction + "_inputs.npz")
        if source_adc:
            with np.load(source_adc / path.name) as saved:
                require(np.array_equal(codes, saved["codes"]) and np.array_equal(query, saved["query_rows"])
                        and np.array_equal(gallery, saved["gallery_rows"]) and
                        np.allclose(q, saved["query"], atol=1e-5, rtol=1e-5), "原配对 ADC 输入复核失败")
            # 保留原始浮点查询，与复用指标使用完全相同的输入。
            shutil.copyfile(source_adc / path.name, path)
        else:
            np.savez(path, query_rows=query, query=q, gallery_rows=gallery, codes=codes)
        for kind in ("projection", "adc"):
            out = target / kind
            args = (labels[query], labels[gallery], split["seen_columns"], split["unseen_columns"], device)
            if kind == "adc" and source_adc:
                copy_scores(source_adc, out, direction, query, gallery)
                metrics = read(source_adc / "directions.json")[direction]
            else:
                scorer = FloatDistances(g, device) if kind == "projection" else pq
                metrics, arrays = evaluate_adc(scorer, q, g if kind == "projection" else codes, *args)
                require(all(np.isfinite(v).all() for v in arrays.values()), "评分出现非有限值")
                np.savez_compressed(out / (direction + "_per_query.npz"), rows=query, **arrays)
                del scorer
            results.setdefault(kind, {})[direction] = metrics
            print("SCORED", target.name, kind, direction, flush=True)
    for kind, metrics in results.items():
        commit(target / kind / "directions.json", metrics)
    return results


def run(args):
    source, cfg, epoch, labels, split, rows, features, continuous = confirm_sources(args)
    out, device = args.output, args.device
    train_index = positions(rows, split["train"])
    train = {k:normalize(v[train_index]) for k,v in features.items()}
    scoring_files = ("evaluation/metrics/continuous.py", "evaluation/metrics/hashing.py",
                     "tools/experiments/pq/evaluate.py", "tools/quantization/pq.py",
                     "methods/ours/PuXIMH/quantization.py", "tools/experiments/posthoc/itq.py")
    signatures = {k:sha(ROOT / k) for k in scoring_files}
    require(all(cfg["code"][k] == v for k,v in signatures.items()), "评分、量化或初始化来源变化")
    original = read(source / "complete.json")
    identity = dict(dataset=args.dataset, fold=args.fold, seed=SEED, paired=str(source),
                    model=original["model_sha256"], input_hash=original["inputs"], guide=cfg["guide"],
                    training_rows=array_sha(split["train"]), code=sha(Path(__file__)),
                    source_config=original["config"], scoring=signatures, device=device,
                    epochs_reference=epoch, head_updates_epochs=epoch - cfg["warmup_epochs"],
                    batch=cfg["batch_pairs"], paired_reference_losses=cfg["losses"],
                    refit_losses={k:cfg["losses"][k] for k in ("adc", "vertex", "pq_mse")},
                    auxiliary_hamming=False, checks_sha256=read(source.parent / "inputs.json")["inner_sha256"],
                    lr=cfg["new_modules_lr"],
                    weight_decay=cfg["weight_decay"], seed_repeats=1, head_init="PCA + 10 ITQ + 10 Lloyd",
                    normalization="per vector L2 before calibration; forward uses head L2",
                    scoring_policy="exact score equality, expected tie metrics; float64 distances",
                    gallery_bytes_per_compact_item=4, distilled_variant="kd32",
                    teacher="detached 512d cosine", student="negative ADC divided by projection dimension",
                    kd_temperature=TEMPERATURE, kd_weight=1, paired_margin=.2, allocation="4 x 256",
                    input_dimensions=dict(g32=32, g64=64, kd32=32),
                    torch=str(torch.__version__), numpy=np.__version__)
    if (out / "config.json").exists():
        require(read(out / "config.json") == identity, "恢复时输入/代码/配置发生变化")
    commit(out / "config.json", identity)
    if (out / "complete.json").exists():
        require(read(out / "complete.json")["results_sha256"] == sha(out / "results.json"), "结果摘要已改变")
        return
    np.save(out / "training_rows.npy", split["train"])
    all_metrics = {}
    cont = out / "continuous512"
    cont.mkdir(exist_ok=True)
    for d, _, _ in DIRECTIONS:
        copy_scores(source / "continuous", cont, d, split["query"], split["gallery"])
    commit(cont / "directions.json", continuous["directions"])
    all_metrics["continuous512"] = continuous["directions"]
    for name, dim in (("original32", 32), ("g32", 32), ("g64", 64), ("kd32", 32)):
        path = out / name
        path.mkdir(exist_ok=True)
        done = path / "complete.json"
        if done.exists():
            all_metrics[name] = read(done)
            continue
        model_file = path / "head.pt"
        head = FourBlockHead(dim).to(device)
        if model_file.exists():
            head.load_state_dict(torch.load(model_file, map_location=device, weights_only=True))
        else:
            if name == "original32":
                state = torch.load(source / "model.pt", map_location="cpu", weights_only=True)
                prefix = "heads.32."
                head.load_state_dict({k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)})
                del state
            else:
                head.initialize(train["image"], train["text"])
                (path / "training.jsonl").write_text("", encoding="utf-8")
                fit(head, train, labels[split["train"]][:, split["seen_columns"]], cfg,
                    identity["head_updates_epochs"], name == "kd32", path, device)
            temp = path / "head.partial"
            torch.save(head.state_dict(), temp)
            os.replace(temp, model_file)
        all_metrics[name] = evaluate(head.eval(), rows, features, labels, split, device, path,
                                     source / "bits32" / "adc" if name == "original32" else None)
        commit(done, all_metrics[name])
    commit(out / "results.json", all_metrics)
    commit(out / "complete.json", dict(complete=True, dataset=args.dataset, fold=args.fold,
                                       results_sha256=sha(out / "results.json"), config_sha256=sha(out / "config.json")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--fold", type=int, choices=[1, 2, 3], required=True)
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.output = args.output.resolve()
    require(not args.output.is_relative_to(args.paired.resolve()), "输出不得写入原配对版目录")
    torch.set_num_threads(settings()["threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / ".lock"), timeout=0):
        run(args)
    print("COMPLETE", args.output, flush=True)


if __name__ == "__main__":
    main()
