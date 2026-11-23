"""完整模型的预热、训练集校准、联合训练及断点恢复。"""
import copy
import json
import math
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from evaluation.feature_io import normalize, sha, write_json
from methods.papers.PuXIM.training import batch, clip, sample_rows
from methods.papers._shared.paired_training import encode_all, seed_all
from tools.experiments.depro_puxim.recovery import restore_recovery, save_recovery
from .model import BASELINE, PuXIMH

WARMUP_EPOCHS = 1
RECOVERY_INTERVAL = 5


def calibrate(model, corpus, output, device, seed):
    fit = copy.copy(corpus)
    fit.rows = np.sort(fit.train)
    # 内层时 fit.train 已排除暂留类。encode_all 用确定性图像预处理并聚合每个样本的全部文本。
    with TemporaryDirectory(prefix="calibration_", dir=output) as tmp:
        path = Path(tmp)
        encode_all(model, fit, clip.tokenize, path, device)
        if not np.array_equal(np.load(path / "rows.npy"), fit.rows):
            raise ValueError("校准特征与训练行号不对应")
        image = normalize(np.load(path / "image.npy"))
        text = normalize(np.load(path / "text.npy"))
        heads = {bits: head.calibrate(image, text, seed) for bits, head in model.heads.items()}
    rows_file = output / "calibration_rows.npy"
    np.save(rows_file, fit.rows)
    write_json(output / "calibration.json", dict(seed=seed, train_pairs=len(fit.rows),
               fit_rows_sha256=sha(rows_file), heads=heads))


def verify_gradients(model, joint):
    params = {"image": model.student.visual.proj, "text": model.student.text_projection,
              "local": model.text_to_patch.weight}
    if joint:
        for bits, head in model.heads.items():
            params["rotation_" + bits] = head.rotation
            params["books_" + bits] = head.books
    for name, param in params.items():
        g = param.grad
        if g is None or not torch.isfinite(g).all() or not g.abs().any():
            raise FloatingPointError("缺失、非有限或全零梯度: " + name)
    if any(p.grad is not None for p in model.teacher.parameters()):
        raise ValueError("冻结教师收到梯度")


def fit(c, weights, device, seed, epochs, output, on_epoch, identity):
    output.mkdir(parents=True, exist_ok=True)
    seed_all(seed)
    rng = np.random.default_rng(seed)
    model = PuXIMH(weights, [c.classes[j] for j in c.seen], device).to(device)
    model.paired_only = identity.get("method") == BASELINE
    opt = model.optimizer()
    recovery = output / "recovery.pt"
    first_epoch = 1
    if recovery.exists():
        first_epoch = restore_recovery(recovery, model, opt, None, rng, identity, device)
        # 检查点已落盘但当轮评价可能中断；回调只补齐尚未提交的产物。
        on_epoch(first_epoch - 1, model)

    log_path = output / "training.jsonl"
    if log_path.exists():
        lines = []
        for line in log_path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                break
            if record["epoch"] < first_epoch:
                lines.append(line)
        log_path.write_text("".join(s + "\n" for s in lines), encoding="utf-8")
    with log_path.open("a", encoding="utf-8") as log:
        for epoch in range(first_epoch, epochs + 1):
            model.train()
            joint = epoch > WARMUP_EPOCHS
            totals = {}
            started = time.perf_counter()
            steps = math.ceil(len(c.train) / batch)
            for step in range(steps):
                rows = sample_rows(c, rng)
                image, tokens, y = c.batch(rows, clip.tokenize, device, train=True, rng=rng)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, terms = model.loss(image, tokens, y, torch.as_tensor(rows, device=device), joint=joint)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"{output} epoch {epoch} step {step}: loss 非有限")
                loss.backward()
                if step == 0 and epoch in (1, WARMUP_EPOCHS + 1):
                    verify_gradients(model, joint)
                    print("GRADIENTS_OK", output, "joint" if joint else "warmup", flush=True)
                opt.step()
                for name, value in dict(terms, total=loss.detach()).items():
                    totals[name] = totals.get(name, 0.) + value.float()
            if epoch == WARMUP_EPOCHS:
                calibrate(model, c, output, device, seed)
            avg = {k: v.item() / steps for k, v in totals.items()}
            record = dict(epoch=epoch, phase="joint" if joint else "warmup", steps=steps, losses=avg,
                          mean_loss=avg["total"], seconds=time.perf_counter() - started)
            print(json.dumps(record), file=log, flush=True)
            print("EPOCH", output, epoch, round(avg["total"], 5), flush=True)
            if epoch == WARMUP_EPOCHS or epoch % RECOVERY_INTERVAL == 0 or epoch == epochs:
                save_recovery(recovery, model, opt, None, rng, epoch + 1, identity, device)
            on_epoch(epoch, model)
    # 调用方提交选轮或完整正式结果后清理本次的优化器恢复文件。
    return recovery


def save_model(model, path):
    state = {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("teacher.")}
    temp = path.with_suffix(".partial")
    torch.save(state, temp)
    os.replace(temp, path)
