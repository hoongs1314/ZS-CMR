"""固定 v1 候选和内层选择。所有比较使用未舍入的双向数值。"""
from math import isfinite

METHODS = ("Budget16", "Role16", "Pair16", "Keep16", "Capacity16", "Base26")
WIDTHS = (16, 32, 64, 128)
DATASETS = ("nuswide", "coco2017", "mirflickr")
REQUIRE_BASE = ("Budget16", "Pair16", "Keep16")
PAIR_SCALES = (2, 6, 12, 13, 16)
SEED = 2026


def checkpoints(dataset):
    """沿用原 MSIH 训练轮次表。"""
    if dataset not in DATASETS:
        raise ValueError(dataset)
    return (10, 30, 50, 70, 100) if dataset == "coco2017" else (1, 3, 5, 7, 10)


def grid(method, bits):
    """保留原档号，16 位含原有诊断，长码使用已归档的裁剪范围。"""
    if bits not in WIDTHS:
        raise ValueError(bits)
    return {
        "Base26": (0,),
        "Role16": tuple(range(6)) if bits == 16 else (2,),
        "Budget16": tuple(range(7)),
        "Pair16": tuple(range(17)) if bits == 16 else PAIR_SCALES,
        "Keep16": tuple(range(20)),
        "Capacity16": tuple(range(10)),
    }[method]


def average(scores, scope, percent=False):
    """按原选择器的计算顺序做双向平均。"""
    values = [scores[d][scope + "_semantics"]["map_all"] for d in ("I2T", "T2I")]
    if not all(isfinite(x) and 0 <= x <= 1 for x in values):
        raise ValueError("内层分数缺失或超界")
    factor = 100 if percent else 1
    return sum(x * factor for x in values) / 2


def choose(method, bits, dataset, checks, baseline=None):
    """先为各档选轮，再按预定范围、已见约束和回退规则选档。"""
    scales = grid(method, bits)
    if tuple(r["epoch"] for r in checks) != checkpoints(dataset):
        raise ValueError("内层检查点不完整")
    if any(tuple(t["scale"] for t in r["tests"]) != scales for r in checks):
        raise ValueError("内层档位不完整或顺序变化")

    def key(item):
        """优先暂留，其次已见、较早轮、较小档号。"""
        score = item["scores"]
        pct = method in REQUIRE_BASE
        return (average(score, "unseen", pct), average(score, "seen", pct),
                -item["epoch"], -item["scale"])

    best = {
        scale: max((dict(epoch=r["epoch"], **r["tests"][i]) for r in checks), key=key)
        for i, scale in enumerate(scales)
    }
    detail = {"epochs": {str(k): v["epoch"] for k, v in best.items()}}
    if method in REQUIRE_BASE:
        if baseline is None:
            raise ValueError("需要同折同码长的 Base26 内层选择")
        allowed = {"Budget16": (2, 3, 4, 5, 6), "Pair16": PAIR_SCALES,
                   "Keep16": (15, 16, 17, 18, 19)}[method]
        reference = average(baseline["scores"], "seen", True)
        gains = {k: average(best[k]["scores"], "seen", True) - reference for k in allowed}
        floor = 1.0 if method == "Budget16" else max(1.0, gains[allowed[0]] * 0.5)
        feasible = [k for k in allowed if gains[k] >= floor]
        eligible = feasible or [allowed[0]]
        detail.update(feasible=feasible, gain_floor=floor, fallback=not feasible)
    elif method == "Capacity16":
        rank = checks[0]["rank"]
        if not isfinite(rank) or any(r["rank"] != rank for r in checks):
            raise ValueError("内层有效秩不一致")
        eligible = range(7, 10) if rank > bits - 2 else range(7)
        detail["effective_rank"] = rank
    else:
        # Role16 仅复用已确认的 A 架构，不再跨库选择角色规则。
        eligible = (2,) if method == "Role16" else (0,)
    chosen = max((best[k] for k in eligible), key=key)
    if method == "Budget16":
        detail["weight"] = (chosen["scale"] - 2) / 4
    return dict(chosen, **detail)
