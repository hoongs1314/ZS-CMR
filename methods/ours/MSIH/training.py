"""从头训练一个固定折。内层与正式阶段由独立的入口调用完成。"""
import json
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import set_seed

import main_gzsl as ms
from trainer.trainer_g_folder import Trainer
from tools.runtime.config import PROTOCOL, split_dir
from .coverage import words
from .evidence import finish_formal, finish_inner, metadata, read_inner, write
from .losses import Auxiliary
from .model import Head, encode
from .selection import checkpoints, grid


def fit_scope(source, inner):
    """核实当前阶段允许拟合的行和监督列。"""
    split = source.split
    rows = split["inner_train" if inner else "train"]
    cols = split["inner_seen_columns" if inner else "seen_columns"]
    if np.intersect1d(rows, split["query"]).size or len(split["train"]) != 5000:
        raise ValueError("正式查询与训练行交叉或训练规模错误")
    if inner:
        train = split["train"]
        valid = train[~source.labels[np.ix_(train, split["heldout_columns"])].any(1)]
        if not np.array_equal(rows, valid) or not np.array_equal(train, split["inner_gallery"]):
            raise ValueError("内层训练或候选不符合固定划分")
        if np.intersect1d(train, split["inner_query_all"]).size:
            raise ValueError("检查行与训练行交叉")
    blocked = np.setdiff1d(np.arange(source.labels.shape[1]), cols)
    if source.labels[np.ix_(rows, blocked)].any() or not np.isin(cols, split["seen_columns"]).all():
        raise ValueError("当前训练行或监督列越界")
    return rows, cols


def initialize(a, cfg, source, data, rows, cols):
    """每次在当前阶段许可的特征上重新选头并初始化优化器。"""
    set_seed(a.seed)
    trainer = Trainer.__new__(Trainer)
    trainer.args = cfg
    models = ms.make_models(cfg)
    trainer.I_tr_source, trainer.T_tr_source = [x.numpy() for x in data.tensors[:2]]
    for model, select in zip(models, (trainer.load_image_init_mask, trainer.load_text_init_mask)):
        mask = select()
        if int(mask.sum()) == 0:
            raise ValueError("未选中任何注意力头")
        model.hard_mask = mask.to(a.device)
        model.update_mask()
    del trainer.I_tr_source, trainer.T_tr_source
    opts = [torch.optim.Adam(m.parameters(), lr=cfg.LR, weight_decay=cfg.WD) for m in models]
    if a.method == "Base26":
        return trainer, models, opts, None, None
    tokens = words(source.samples, rows)
    if a.method == "Capacity16":
        from .capacity.head import Head as CapacityHead
        head = CapacityHead(data, cols, a.device, tokens, a.bits)
    else:
        head = Head(data, cols, a.device, tokens, a.bits, a.method)
    loss = Auxiliary("CSJoint", source, rows, cfg, a.mode == "inner")
    return trainer, models, opts, head, loss


def train_epoch(trainer, models, loader, opts, loss, epoch):
    """沿用原图文增广、优化顺序和掩码更新时点。"""
    cfg = trainer.args
    for m in models:
        m.train()
        m.set_alpha(epoch - 1)
    if loss is None:
        totals = {"total": ms.train_epoch(trainer, models, loader, opts)}
    else:
        totals = {}
        for batch in loader:
            inputs = tuple(x.to(cfg.device) for x in batch[:4])
            stats = loss.step(trainer, models, opts, inputs, batch[5])
            for key, value in stats.items():
                totals[key] = totals.get(key, 0.0) + float(value) * len(inputs[0]) / len(loader.dataset)
    if epoch == 1 or epoch % cfg.EVAL_INTERVAL == 0:
        with torch.no_grad():
            for m in models:
                m.mask.mask.copy_(trainer.sparse_softmax(m.mask.mask))
    return totals


def readout(a, models, head, batches, scales, query_count, tokens):
    """用单塔输入和查询角色编码。源数据中的标签不传给读出头。"""
    if head is None:
        return {0: ms.encode(models, batches, a.device)}
    return encode(models, batches, a.device, head, scales, query_count, tokens)


def validate_codes(codes, rows, bits):
    """检查两塔的行数、宽度、符号域和整塔坍塌。"""
    for arr in codes:
        if arr.shape != (rows, bits) or not np.isin(arr, (-1, 1)).all() or not (arr != arr[:1]).any():
            raise ValueError("二值码维度、符号或多样性异常")


def evaluate_inner(a, source, models, head, validation, tokens, epoch):
    """复用同轮两塔轨迹，分别评价每个原始档号。"""
    s = source.split
    q, g = s["inner_query_all"], s["inner_gallery"]
    scales = grid(a.method, a.bits)
    variants = readout(a, models, head, DataLoader(validation, batch_size=128), scales, len(q), tokens)
    record = dict(epoch=epoch, tests=[])
    if a.method == "Capacity16":
        record["rank"] = head.rank
        head.stats.clear()
    arrays = dict(query=q, gallery=g)
    for scale, codes in variants.items():
        validate_codes(codes, len(q) + len(g), a.bits)
        arrays[f"v{scale}"] = np.stack(codes)
        scores = {}
        for i, direction in enumerate(("I2T", "T2I")):
            scores[direction], _ = ms.evaluate_direction_v11(
                codes[i][:len(q)], codes[1-i][len(q):], source.labels[q], source.labels[g],
                s["inner_seen_columns"], s["heldout_columns"], a.device,
            )
        record["tests"].append(dict(scale=scale, scores=scores))
    np.savez_compressed(a.output / f"codes{epoch}.npz", **arrays)
    return record


def save_formal(a, source, run, models, head):
    """保存正式重训权重、拟合状态与按固定行号排列的两塔哈希码。"""
    selection = run["selection"]
    scale = selection["scale"]
    state = dict(method=a.method, epoch=selection["epoch"], scale=scale, config=run["config"],
                 seed=a.seed, fold=a.fold, fingerprint=source.fingerprint, class_names=False,
                 models=[m.state_dict() for m in models], masks=[m.hard_mask.cpu() for m in models])
    if head is not None:
        state.update(extra=head.state_dict(), coverage=[b.snapshot() for b in head.cover])
        if a.method == "Capacity16":
            state.update(head.export())
    torch.save(state, a.output / "last.pt")
    payload = dict(dataset=a.dataset, fold=a.fold, stage="formal", protocol=a.protocol,
                   manifest_id=source.fingerprint["manifest_id"], seed=a.seed)
    for subset in ("query", "gallery"):
        rows = source.split[subset]
        tokens = words(source.samples, rows) if head is not None else None
        codes = readout(a, models, head, source.batches(rows), [scale],
                        len(rows) if subset == "query" else 0, tokens)[scale]
        validate_codes(codes, len(rows), a.bits)
        payload[subset + "_rows"] = rows
        payload[subset + "_image"], payload[subset + "_text"] = codes
    np.savez_compressed(a.output / "hash_codes.npz", **payload)
    finish_formal(a, run, source)


def run_fold(a):
    """独立执行一个阶段，禁止从检查模型继续正式训练。"""
    if PROTOCOL != "v1":
        raise ValueError("只支持 v1")
    inner = a.mode == "inner"
    points = checkpoints(a.dataset)
    torch.set_num_threads(2)
    torch.cuda.set_device(torch.device(a.device))
    torch.backends.cuda.matmul.allow_tf32 = False
    if a.cache is None:
        source = ms.FrozenHeadSource(split_dir(a.dataset), a.fold, a.device)
    else:
        from .cached_heads import CachedHeads
        source = CachedHeads(split_dir(a.dataset), a.fold, a.device, a.cache, a.cache_extra)
    rows, cols = fit_scope(source, inner)
    run = metadata(a, source, rows)
    baseline = None
    if a.baseline is not None:
        chosen, signature = read_inner(a.baseline, "Base26", run)
        baseline = dict(scores=chosen["scores"], epoch=chosen["epoch"], run_sha256=signature)
        run["baseline"] = baseline
    epochs = points[-1]
    if not inner:
        selected, signature = read_inner(a.inner, a.method, run, baseline)
        epochs = selected["epoch"]
        run.update(selection=selected, inner_run_sha256=signature)
    cfg = ms.model_config("coco" if a.dataset == "coco2017" else a.dataset,
                          SimpleNamespace(bits=a.bits, epochs=epochs, device=a.device,
                                          seed=a.seed, token_mixup="linear"))
    run["config"] = vars(cfg)
    a.output.mkdir(parents=True, exist_ok=False)
    write(a.output / "inputs.json", run)
    if not inner:
        write(a.output / "selection.json", dict(selected, inner_run_sha256=signature))

    data = source.training_data(rows)
    validation = tokens = None
    if inner:
        indices = np.concatenate([source.split["inner_query_all"], source.split["inner_gallery"]])
        validation = source.training_data(indices)
        if a.method != "Base26":
            tokens = words(source.samples, indices)
    trainer, models, opts, head, loss = initialize(a, cfg, source, data, rows, cols)
    loader = DataLoader(data, batch_size=128, shuffle=True, num_workers=0)
    checks = []
    with (a.output / f"{a.mode}.jsonl").open("x", encoding="utf-8") as log:
        for epoch in range(1, epochs + 1):
            totals = train_epoch(trainer, models, loader, opts, loss, epoch)
            print(json.dumps(dict(epoch=epoch, **totals), allow_nan=False), file=log, flush=True)
            if (inner and epoch in points) or (not inner and epoch == epochs):
                if head is not None:
                    head.refresh(models, data, a.device)
                if inner:
                    checks.append(evaluate_inner(a, source, models, head, validation, tokens, epoch))
    if inner:
        finish_inner(a, run, checks, baseline)
    else:
        save_formal(a, source, run, models, head)
