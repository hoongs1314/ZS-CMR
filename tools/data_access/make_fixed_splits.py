#!/usr/bin/env python3
"""从公共整理结果生成三折 any-unseen 广义零样本检索划分；仅依赖 NumPy。"""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np

VERSION = "1.1.0"

# 在训练前固定的 MIRFlickr 24 类协议；保持严格包含关系在同组。
MIRFLICKR_GROUPS = (
    ("animals", "bird", "car", "dog", "flower", "plant_life", "transport", "tree"),
    ("baby", "female", "food", "indoor", "male", "night", "people", "portrait"),
    ("clouds", "lake", "river", "sea", "sky", "structures", "sunset", "water"),
)


def category_groups(dataset, names):
    """返回任务标签列索引；固定分组按名称匹配，不依赖源矩阵列顺序。"""
    if dataset == "mirflickr":
        expected = {name for group in MIRFLICKR_GROUPS for name in group}
        require(len(names) == len(expected) and set(names) == expected,
                f"MIRFlickr 固定分组需要完整 24 类；缺失 {sorted(expected - set(names))}；"
                f"额外 {sorted(set(names) - expected)}")
        groups = [np.asarray([names.index(name) for name in group], dtype=np.int64)
                  for group in MIRFLICKR_GROUPS]
        return groups, "mirflickr_fixed_24_v1"
    return np.array_split(np.arange(len(names), dtype=np.int64), 3), "alphabetical_3fold_v1"



def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def make_fold(labels, eligible, unseen, train_size, query_size, seed, names=None):
    """所有样本索引指向完整公共数据矩阵；类别索引指向 labels_task.npy。"""
    seen = np.setdiff1d(np.arange(labels.shape[1]), unseen)
    y = labels[eligible]
    has_seen = y[:, seen].any(axis=1)
    has_unseen = y[:, unseen].any(axis=1)
    require(np.all(has_seen | has_unseen), "候选池存在没有任务类别标签的样本")
    seen_only = eligible[has_seen & ~has_unseen]
    unseen_only = eligible[has_unseen & ~has_seen]
    mixed = eligible[has_seen & has_unseen]
    any_unseen = eligible[has_unseen]
    class_names = names if names is not None else [str(i) for i in range(labels.shape[1])]
    pool_counts = labels[seen_only].sum(axis=0)
    missing_pool = [class_names[i] for i in seen if pool_counts[i] == 0]
    require(not missing_pool,
            f"纯已见候选池缺少这些已见类别：{missing_pool}；"
            "请调整类别分组；改变随机种子或减小样本数量无法补齐这些类别")
    require(len(seen_only) >= train_size + query_size,
            f"纯已见样本只有 {len(seen_only)}，需要训练 {train_size} + 查询 {query_size}；"
            "请审查类别分组或显式调整样本数量")
    require(len(any_unseen) > query_size,
            f"含未见类样本只有 {len(any_unseen)}，不足以抽取查询 {query_size} 并保留检索库")
    rng = np.random.default_rng(seed)
    source_order = rng.permutation(seen_only)
    query_s = source_order[:query_size]
    train = source_order[query_size:query_size + train_size]
    training_counts = labels[train].sum(axis=0)
    missing_train = [class_names[i] for i in seen if training_counts[i] == 0]
    require(not missing_train,
            f"本次训练抽样未覆盖这些已见类别：{missing_train}；"
            "请显式增加训练数量或调整随机种子，不自动重抽")
    query_u = rng.permutation(any_unseen)[:query_size]
    query = np.sort(np.concatenate([query_s, query_u]))
    gallery = np.setdiff1d(eligible, query)
    result = {
        "train": np.sort(train), "query": query, "gallery": gallery,
        "seen_columns": seen, "unseen_columns": np.asarray(unseen),
        "eligible": eligible,
        "pool_seen_only": seen_only, "pool_unseen_only": unseen_only, "pool_mixed": mixed,
        "query_with_unseen": np.sort(query_u),
    }
    for name, pool in (("seen_only", seen_only), ("unseen_only", unseen_only), ("mixed", mixed)):
        result[f"query_{name}"] = np.intersect1d(query, pool)
        result[f"gallery_{name}"] = np.intersect1d(gallery, pool)
    require(not labels[train][:, unseen].any(), "训练集包含未见类标签")
    require(not np.intersect1d(query, gallery).size, "查询集与检索库重叠")
    require(not np.intersect1d(train, query).size, "训练集与查询集重叠")
    require(np.isin(train, gallery).all(), "训练集应是统一检索库的子集")
    require(np.array_equal(np.union1d(query, gallery), np.sort(eligible)),
            "候选样本未完整进入查询或检索库")
    return {k: np.asarray(v, dtype=np.int64) for k, v in result.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {VERSION}")
    parser.add_argument("--input", type=Path, required=True, help="prepare_datasets.py 的完整输出目录")
    parser.add_argument("--output", type=Path, required=True, help="新的或空的划分输出目录")
    parser.add_argument("--train-size", type=int, default=5000, help="每折训练样本数，默认 5000")
    parser.add_argument("--queries-per-pool", type=int, default=2000,
                        help="纯已见/含未见两池各抽取的查询数，默认各 2000")
    parser.add_argument("--seed", type=int, default=2024)
    args = parser.parse_args()
    base, out = args.input.resolve(), args.output.resolve()
    require(args.train_size > 0 and args.queries_per_pool > 0 and args.seed >= 0,
            "样本数量必须为正，随机种子必须非负")
    require(base != out, "划分输出不能覆盖公共数据目录")
    require(not out.exists() or (out.is_dir() and not any(out.iterdir())),
            "输出目录非空，请指定一个新的划分目录")
    metadata = read_json(base / "metadata.json")
    report = read_json(base / "report.json")
    require(report.get("status") == "complete", "公共数据处理尚未完成")
    dataset = metadata["dataset"]
    require(dataset in ("coco", "nuswide", "mirflickr"), f"尚不支持数据集：{dataset}")
    categories = read_json(base / "categories.json")
    source_labels = np.load(base / "labels.npy", mmap_mode="r")
    cols = categories["columns"]
    require(source_labels.ndim == 2 and source_labels.shape[1] == len(cols),
            "类别映射与标签矩阵不匹配")
    require([c["column"] for c in cols] == list(range(len(cols))), "源类别列号必须连续")
    if dataset == "nuswide":
        source_columns = categories["common21_columns"]
        subset_name = "common21_nonempty_1k"
        text_kind = "tags_1k"
    else:
        source_columns = list(range(source_labels.shape[1]))
        subset_name = "labeled_with_text"
        text_kind = "caption" if dataset == "coco" else "tags"
    source_columns = sorted(source_columns, key=lambda i: cols[i]["name"])
    names = [cols[i]["name"] for i in source_columns]
    require(len(names) >= 3 and len(names) == len(set(names)), "类别名称重复或不足三类")
    selected = np.asarray(source_labels[:, source_columns])
    require(np.isin(selected, [0, 1]).all(), "任务标签必须是二值多标签矩阵")
    labels = selected.astype(np.uint8)
    with np.load(base / "subsets.npz") as subsets:
        eligible = np.sort(subsets[subset_name])
    require(eligible.ndim == 1 and np.issubdtype(eligible.dtype, np.integer),
            "筛选索引必须是一维整数数组")
    require(len(eligible) > 0 and len(np.unique(eligible)) == len(eligible)
            and eligible.min() >= 0 and eligible.max() < len(labels), "筛选索引重复、为空或越界")
    sample_ids = set()
    count = 0
    with (base / "samples.jsonl").open(encoding="utf-8") as stream:
        for row, line in enumerate(stream):
            sample = json.loads(line)
            require(sample["row_index"] == row, "样本清单行号与矩阵顺序不一致")
            require(sample["sample_id"] not in sample_ids, "样本 ID 重复")
            sample_ids.add(sample["sample_id"])
            count += 1
    require(count == len(labels) == report["samples"], "样本清单、标签和报告数量不一致")
    groups, grouping = category_groups(dataset, names)
    folds = {}
    summaries = {}
    for fold_no, unseen in enumerate(groups, start=1):
        try:
            fold = make_fold(labels, eligible, unseen, args.train_size,
                             args.queries_per_pool, args.seed + fold_no - 1, names)
        except ValueError as error:
            raise ValueError(f"第 {fold_no} 折（未见组 {'ABC'[fold_no - 1]}）：{error}") from None
        folds[fold_no] = fold
        training_counts = labels[fold["train"]].sum(axis=0)
        pool_counts = labels[fold["pool_seen_only"]].sum(axis=0)
        uncovered = [names[i] for i in fold["seen_columns"] if training_counts[i] == 0]
        # 缺少相关检索结果的查询仍保留，后续 AP 记 0，同时报告数量。
        overall_covered = labels[fold["gallery"]].any(axis=0)
        unseen_covered = overall_covered & np.isin(np.arange(len(names)), unseen)
        q = fold["query"]
        qu = fold["query_with_unseen"]
        summaries[str(fold_no)] = {
            "held_out_group": "ABC"[fold_no - 1],
            "counts": {key: len(value) for key, value in fold.items()
                       if key not in ("seen_columns", "unseen_columns")},
            "seen_pool_class_counts": {names[i]: int(pool_counts[i]) for i in fold["seen_columns"]},
            "minimum_seen_pool_class_count": int(pool_counts[fold["seen_columns"]].min()),
            "training_class_counts": {names[i]: int(training_counts[i]) for i in fold["seen_columns"]},
            "minimum_training_class_count": int(training_counts[fold["seen_columns"]].min()),
            "seen_classes_without_training_examples": uncovered,
            "queries_without_overall_positive": int((~labels[q][:, overall_covered].any(axis=1)).sum()),
            "unseen_queries_without_unseen_positive": int((~labels[qu][:, unseen_covered].any(axis=1)).sum()),
        }
    classes = {
        "columns": [{"column": i, "source_column": c, "name": names[i]}
                    for i, c in enumerate(source_columns)],
        "groups": {name: [names[i] for i in group] for name, group in zip("ABC", groups)},
    }
    from tools.data_access.fixed_splits import validate_content
    validate_content("coco2017" if dataset == "coco" else dataset, labels, classes, folds)
    # 三折均满足数量和隔离要求后再落盘，避免交付部分成功的实验划分。
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "labels_task.npy", labels)
    for fold_no, fold in folds.items():
        np.savez(out / f"fold_{fold_no}.npz", **fold)
    write_json(out / "classes.json", classes)
    write_json(out / "protocol.json", {
        "version": VERSION, "dataset": dataset, "coco_year": metadata.get("coco_year"),
        "base_directory": str(base), "input_subset": subset_name, "text_kind": text_kind,
        "class_order": "alphabetical task-label columns; groups defined in classes.json",
        "grouping": grouping,
        "training_coverage": "every seen class must occur in the pure-seen pool and selected training set; otherwise fail before writing",
        "runtime": {"python": platform.python_version(), "numpy": np.__version__},
        "script_sha256": sha256(Path(__file__)),

        "fold_seeds": [args.seed + i for i in range(3)],
        "train_size": args.train_size, "queries_per_pool": args.queries_per_pool,
        "query_sampling": "random within pure-seen and any-unseen pools; no forced pure-unseen/mixed ratio",
        "assignment": "any unseen target label excludes sample from training; mixed labels retained",
        "gallery": "all eligible non-query samples, including training samples; unified for every query",
        "index_space": "global row_index in base samples.jsonl and labels_task.npy",
        "evaluation": {
            "overall": "all queries against the full gallery; relevant if any task label overlaps",
            "unseen_semantics": "query_with_unseen against the same full gallery and same ranking; relevant if any unseen task label overlaps",
            "seen_semantics": "queries carrying seen labels (query_seen_only plus query_mixed), same full gallery/ranking; relevance uses seen task labels",
            "diagnostics": "also report pure-seen, pure-unseen, mixed query groups separately",
            "ap_at_50": "sum of precision at relevant ranks through 50 divided by min(total relevant gallery items, 50); zero-positive query AP=0; report its count",
            "classification": "custom multi-label generalized zero-shot retrieval protocol, not an assertion of original MSIH splits",
        },
        "sources_sha256": {name: sha256(base / name) for name in
                           ("metadata.json", "report.json", "samples.jsonl", "labels.npy",
                            "categories.json", "subsets.npz", "texts.jsonl")},
    })
    write_json(out / "report.json", {"status": "complete", "version": VERSION,
                                    "grouping": grouping, "dataset": dataset,
                                    "eligible_samples": len(eligible), "classes": len(names),
                                    "folds": summaries})
    print(json.dumps({"dataset": dataset, "eligible_samples": len(eligible),
                      "class_groups": [len(g) for g in groups],
                      "fold_counts": {k: v["counts"] for k, v in summaries.items()}},
                     ensure_ascii=False, indent=2), flush=True)
    print(f"划分输出：{out}", flush=True)


if __name__ == "__main__":
    main()
