"""检查 v2 数据完整性及隔离条件 可选核对全部图文和冻结特征"""
import argparse
import os
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .common import DATASETS, INDEX, read_json, require, write_json
from .reader import load_fold, load_pairs, open_features, validate_release


def check_partition(parent, subsets, groups):
    """检查完备性以及同源图是否跨集合"""
    require(np.array_equal(np.sort(np.concatenate(subsets)), parent), "样本重叠或遗漏")
    for group in groups:
        count = [np.isin(group, ids).sum() for ids in subsets]
        require(not sum(count) or max(count) == len(group), "同一原图出现在不同集合")


def check_stage(y, split, groups, inner=False):
    """独立用标签总数和未见标签数还原预期训练与测试语义"""
    prefix = "inner_" if inner else ""
    dev = split[prefix + "dev"]
    query = split["inner_query_all" if inner else "query"]
    gallery = split[prefix + "gallery"]
    parent = split["train" if inner else "eligible"]
    check_partition(parent, [dev, query, gallery], groups)
    seen = split[prefix + "seen_columns"]
    unseen = split["heldout_columns" if inner else "unseen_columns"]
    columns = split["seen_columns"] if inner else np.arange(y.shape[1])
    require(np.array_equal(np.sort(np.r_[seen, unseen]), columns), "类别交集或缺失")
    u = y[:, unseen].sum(1)
    n = y.sum(1)
    train = split[prefix + "train"]
    require(np.array_equal(train, dev[u[dev] == 0]), "训练集过滤不正确")
    require(np.array_equal(split[prefix + "excluded"], dev[u[dev] > 0]), "排除池不正确")
    require(y[np.ix_(train, seen)].any(0).all(), "训练缺少已见类")
    for kind, ids in (("query", query), ("gallery", gallery)):
        counts = u[ids]
        masks = dict(seen_only=counts == 0, unseen_only=counts == n[ids],
                     mixed=(counts > 0) & (counts < n[ids]), with_seen=counts < n[ids],
                     with_unseen=counts > 0)
        for name, mask in masks.items():
            key = prefix + kind + "_" + name
            if key == "inner_query_with_unseen":
                key = "inner_query"
            require(np.array_equal(ids[mask], split[key]), f"{key} 分组不符")
        require(y[np.ix_(ids, unseen)].any(0).all(), "未见类缺少查询或候选")
        if not inner:
            pure = split[kind + "_unseen_only"]
            require(y[np.ix_(pure, unseen)].any(0).all(), "纯未见分组缺少类别")
    if not inner:
        require(y[np.ix_(split["query_mixed"], unseen)].any(0).all(), "混合查询缺少类别")
        require(np.array_equal(split["extended_query"], np.union1d(split["excluded"],
                                                                  split["query_with_unseen"])), "扩展查询不符")


def audit(root=INDEX, processed=None, features=False):
    """校验正式签名及所有折 可额外审核预处理基表和全局缓存"""
    result = validate_release(root)
    summary = {}
    for dataset, cfg in DATASETS.items():
        mapping = read_json(Path(root) / dataset / "classes.json")
        names = np.asarray([c["name"] for c in mapping["columns"]])
        y, first = load_fold(dataset, 1, root)
        ids = first["eligible"]
        require(np.array_equal(ids, np.unique(ids)) and ids[0] >= 0 and ids[-1] < len(y), "全局行号异常")
        require(y[ids].any(1).all() and np.isin(y, [0, 1]).all(), "任务标签异常")
        require(sorted(sum(cfg["groups"].values(), [])) == sorted(names), "类别轮换不完整")
        for i, letter in enumerate(cfg["groups"], 1):
            _, s = load_fold(dataset, i, root)
            for key in ("eligible", "dev", "query", "gallery"):
                require(np.array_equal(first[key], s[key]), f"{key} 在折间变化")
            require(names[s["unseen_columns"]].tolist() == cfg["groups"][letter], "未见名单不符")
            require(names[s["heldout_columns"]].tolist() == cfg["heldout"][letter], "模拟未见名单不符")
            check_stage(y, s, cfg["same_image_rows"])
            check_stage(y, s, cfg["same_image_rows"], inner=True)
        record = dict(eligible=len(ids), classes=len(names), folds=result[dataset],
                      image_groups=cfg["same_image_rows"])
        if processed:
            folder = Path(processed) / (dataset + "_base")
            if not folder.exists():
                folder = folder.with_name(folder.name + "_v1")
            source = np.load(folder / "labels.npy", allow_pickle=False)
            require(np.array_equal(source[:, [c["source_column"] for c in mapping["columns"]]], y),
                    "基础标签映射错误")
            pairs = load_pairs(dataset, folder, ids, root)
            for key in ("image_path", "sample_id"):
                require(len({p[key] for p in pairs}) == len(ids), f"{key} 重复")
            by_id = defaultdict(list)
            for pair in pairs:
                by_id[pair["original_id"]].append(pair["row_index"])
            require([v for v in by_id.values() if len(v)>1] == cfg["same_image_rows"], "原图分组不符")
            record.update(pairs=len(pairs), texts=sum(len(p["texts"]) for p in pairs))
            del pairs, by_id
            if features:
                cache = open_features(dataset, Path(processed) / (dataset + "_clip_global"), root)
                for batch in np.array_split(ids, 64):
                    for values in cache.take(batch):
                        require(np.isfinite(values).all() and (values != 0).any(1).all(), "特征无效")
                record["verified_feature_rows"] = len(ids)
        summary[dataset] = record
    return {"status":"passed", "version":"v2", "datasets":summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(os.getenv("ZS_CMR_V2_INDEX", INDEX)).expanduser())
    parser.add_argument("--processed", type=Path)
    parser.add_argument("--features", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.features and not args.processed:
        parser.error("--features 需指定 --processed")
    result = audit(args.root, args.processed, args.features)
    if args.report:
        write_json(args.report, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
