"""只读校验历史三折标签、名单及原版检查集"""
from pathlib import Path

import numpy as np

from tools.runtime.config import REPOSITORY, V1_CHECKS, folds_for, manifest_id
from .gzsl_v2.common import read_json, read_npz, require


def validate(split, labels):
    """核验 v1 的训练入库规则和查询隔离"""
    t, q, g, s, u = (split[k] for k in ("train", "query", "gallery", "seen_columns", "unseen_columns"))
    require(len(t) == len(np.unique(t)) == 5000 and len(q) == 4000, "v1 训练或查询规模不符")
    require(np.array_equal(np.sort(np.r_[q, g]), np.sort(split["eligible"])) and
            not np.intersect1d(q, g).size and np.isin(t, g).all(), "v1 查询与图库须互斥且训练集须入库")
    require(np.array_equal(np.sort(np.r_[s, u]), np.arange(labels.shape[1])), "v1 类别划分不符")
    require(not labels[t][:, u].any() and labels[t][:, s].any(0).all()
            and labels[q][:, u].any(1).sum() == 2000, "v1 监督或查询类别不符")
    return t, q, g, s, u


def load_fold(directory, dataset, fold):
    """逐数组核对旧版索引并附加同折的冻结检查名单"""
    from .fixed_splits import array_sha
    folds_for(dataset, [fold], protocol="v1")
    manifest_id("v1")
    directory = Path(directory)
    expected = read_json(REPOSITORY / "config/fixed_splits.json")[dataset]
    y = np.load(directory / "labels_task.npy", mmap_mode="r", allow_pickle=False)
    require(read_json(directory / "classes.json") == expected["classes"] and
            array_sha(y) == expected["labels"], "v1 标签或类别映射签名不符")
    split = read_npz(directory / f"fold_{fold}.npz")
    require({k: array_sha(v) for k, v in split.items()} == expected["folds"][str(fold)],
            "v1 折签名不符，禁止混用或重抽")
    from .catalog import dataset_shapes
    full, count, classes = dataset_shapes("v1")[dataset]
    require(y.shape == (full, classes) and len(split["eligible"]) == count and y.dtype == np.uint8,
            "v1 标签维度或类型不符")
    require(all(v.ndim == 1 and v.dtype.kind in "iu" for v in split.values()), "v1 需要一维整数索引")
    validate(split, y)
    checks = read_npz(V1_CHECKS / dataset / f"fold_{fold}.npz")
    entries = read_json(V1_CHECKS / "manifest.json")["folds"]
    ref = next(r for r in entries if r["dataset"] == dataset and r["fold"] == fold)
    require({k: dict(shape=list(v.shape), dtype=str(v.dtype), sha256=array_sha(v))
             for k, v in checks.items()} == ref["arrays"], "v1 检查名单签名不符")
    # 原检查集取自图库，内层图库为外层训练池，绝不以外层查询选轮
    check, held = checks["check"], checks["heldout_columns"]
    train = split["train"]
    require(len(check) == 1000 and np.isin(check, split["gallery"]).all()
            and not np.intersect1d(check, train).size and not y[check][:, split["unseen_columns"]].any()
            and np.array_equal(checks["inner_gallery"], train)
            and np.array_equal(checks["inner_train"], train[~y[train][:, held].any(1)])
            and np.array_equal(checks["inner_query"], check[y[check][:, held].any(1)]),
            "v1 内外层检查不匹配")
    require(np.array_equal(checks["outer_seen_columns"], split["seen_columns"]) and
            np.array_equal(checks["outer_unseen_columns"], split["unseen_columns"]), "v1 检查集类别不符")
    split.update(checks, inner_query_all=check)
    split["query_with_seen"] = split["query"][y[split["query"]][:, split["seen_columns"]].any(1)]
    split["inner_query_with_seen"] = check[y[check][:, checks["inner_seen_columns"]].any(1)]
    for v in split.values():
        v.flags.writeable = False
    return y, split
