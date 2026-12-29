"""按已确认的 4/4/3 方案从冻结来源生成新目录 全部索引沿用零基全局行号"""
import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .common import DATASETS, HERE, INDEX, SPEC, identity, read_json, require, sha, signature, write_json


def source_data(folder, cfg):
    """从固定来源提取任务列和有效行 保持全局标签矩阵行号不变"""
    hashes = cfg["source_sha256"]
    for name in ("labels_task.npy", "classes.json"):
        digest = sha(folder / name)
        if name == "classes.json":
            # 旧索引在 Windows 导出 Linux 镜像只改变换行符
            content = (folder / name).read_bytes().replace(b"\r\n", b"\n")
            digest = hashlib.sha256(content.replace(b"\n", b"\r\n")).hexdigest()
        require(digest == hashes[name], f"{folder / name} 源文件变动")
    with np.load(folder / "fold_1.npz", allow_pickle=False) as data:
        original = np.sort(data["eligible"].astype("<i8"))
    require(hashlib.sha256(original.tobytes()).hexdigest() == hashes["eligible"], "来源有效样本变动")
    old = read_json(folder / "classes.json")["columns"]
    kept = [col for col in old if col["name"] not in cfg["removed"]]
    columns = [dict(col, v1_column=col["column"], column=i) for i, col in enumerate(kept)]
    names = [col["name"] for col in columns]
    require(sorted(names) == sorted(sum(cfg["groups"].values(), [])), "类别分组缺失或重复")
    matrix = np.load(folder / "labels_task.npy", allow_pickle=False)
    labels = np.ascontiguousarray(matrix[:, [c["v1_column"] for c in columns]])
    valid = labels[original].any(axis=1)
    excluded = original[~valid]
    if cfg["removed"]:
        require(len(excluded) == 889 and (matrix[excluded].sum(1) == 1).sum() == 516,
                "MIRFlickr 父标签清理数量异常")
    else:
        require(not len(excluded), "不允许额外删除样本")
    mapping = dict(columns=columns, groups=cfg["groups"], heldout=cfg["heldout"], removed=cfg["removed"])
    return labels, original[valid], excluded, mapping


def partition(labels, rows, seed, duplicates):
    """按稀有标签分层抽样并等量交换同源图片"""
    # 在当前层重新计算类别频数 同频取任务矩阵中靠前的列
    y = labels[rows]
    frequencies = y.sum(axis=0)
    strata = np.where(y, frequencies, len(rows) + 1).argmin(axis=1)
    order = np.random.default_rng(seed).permutation(len(rows))
    parts = {"query": [], "gallery": [], "dev": []}
    for col in range(y.shape[1]):
        layer = rows[order[strata[order] == col]]
        nq = int(len(layer) * 0.1 + 0.5)
        ng = int(len(layer) * 0.3 + 0.5)
        parts["query"].append(layer[:nq])
        parts["gallery"].append(layer[nq:nq + ng])
        parts["dev"].append(layer[nq + ng:])
    pools = {key: np.sort(np.concatenate(values)) for key, values in parts.items()}
    swaps = []
    if duplicates:
        # 优先让同源组进候选库 避免同一原图同时进入训练和检索
        blocked = set(sum(duplicates, []))
        for group in duplicates:
            locations = {i: key for key, ids in pools.items() for i in group if i in ids}
            if not locations:
                continue
            require(len(locations) == len(group), "同源组只部分进入当前划分")
            target = next(key for key in ("gallery", "dev", "query") if key in locations.values())
            for row, origin in locations.items():
                if origin == target:
                    continue
                # 只交换完整标签完全相同的单例 按全局行号距离和行号确定唯一选择
                dest = pools[target]
                options = dest[(labels[dest] == labels[row]).all(axis=1)]
                partner = min((int(x) for x in options if x not in blocked), key=lambda x: (abs(x-row), x))
                pools[origin][pools[origin] == row] = partner
                dest[dest == partner] = row
                blocked.add(partner)
                swaps.append(dict(row=row, partner=partner, origin=origin, target=target))
        for ids in pools.values():
            ids.sort()
    require(np.array_equal(np.sort(np.concatenate(list(pools.values()))), rows), "划分重叠或遗漏")
    return pools, swaps


def classify(labels, pools, seen, unseen):
    """分离全量纯已见训练集和含未见样本 并标记两侧的语义分组"""
    result = dict(pools, seen_columns=seen, unseen_columns=unseen)
    dev = pools["dev"]
    held = labels[np.ix_(dev, unseen)].any(1)
    result["train"], result["excluded"] = dev[~held], dev[held]
    for key in ("query", "gallery"):
        ids = pools[key]
        s = labels[np.ix_(ids, seen)].any(1)
        u = labels[np.ix_(ids, unseen)].any(1)
        result[key + "_seen_only"] = ids[s & ~u]
        result[key + "_unseen_only"] = ids[u & ~s]
        result[key + "_mixed"] = ids[s & u]
        result[key + "_with_seen"] = ids[s]
        result[key + "_with_unseen"] = ids[u]
    return result


def make_fold(labels, pools, eligible, names, cfg, letter):
    """为一折生成外层正式名单和内层选参名单"""
    unseen = np.flatnonzero(np.isin(names, cfg["groups"][letter]))
    seen = np.flatnonzero(~np.isin(names, cfg["groups"][letter]))
    outer = classify(labels, pools, seen, unseen)
    outer["eligible"] = eligible
    outer["extended_query"] = np.union1d(outer["query_with_unseen"], outer["excluded"])
    # 内层只能从该折的正式训练行中划分
    held = np.flatnonzero(np.isin(names, cfg["heldout"][letter]))
    require(np.isin(held, seen).all() and len(held) == len(cfg["heldout"][letter]), "模拟未见类越界")
    inner_pools, swaps = partition(labels, outer["train"], SPEC["inner_seed"], cfg["same_image_rows"])
    inner = classify(labels, inner_pools, np.setdiff1d(seen, held), held)
    inner["query_all"] = inner.pop("query")
    inner["query"] = inner.pop("query_with_unseen")
    outer["heldout_columns"] = inner.pop("unseen_columns")
    outer.update({"inner_" + k: v for k, v in inner.items()})
    return {k: v.astype("<i8", copy=False) for k, v in outer.items()}, swaps


def check_counts(labels, s, expected, number):
    """核对方案中的每折规模及各类别支持度"""
    keys = ["train", "excluded", "query_seen_only", "query_unseen_only", "query_mixed",
            "gallery_seen_only", "gallery_unseen_only", "gallery_mixed"]
    outer_counts = [len(s[k]) for k in keys]
    inner_counts = [len(s[k]) for k in ("inner_train", "inner_query", "inner_gallery")]
    # 全局类别列顺序不变 每类计数可回溯长尾和零样本覆盖
    support = {k: labels[s[k]].sum(0) for k in keys + ["inner_train", "inner_query", "inner_gallery"]}
    held = s["heldout_columns"]
    inner_counts.extend(int(support[k][held].min()) for k in ("inner_query", "inner_gallery"))
    require(outer_counts == expected["outer"][number-1], f"第 {number} 折外层规模不符 {outer_counts}")
    require(inner_counts == expected["inner"][number-1], f"第 {number} 折内层规模不符 {inner_counts}")
    minima = [int(support["train"][s["seen_columns"]].min())]
    minima += [int(support[k][s["unseen_columns"]].min()) for k in (
        "query_unseen_only", "query_mixed", "gallery_unseen_only")]
    minima.append(int(support["inner_train"][s["inner_seen_columns"]].min()))
    require(min(minima + inner_counts) > 0, "存在无覆盖的类别")
    return dict(sizes={k: len(v) for k, v in s.items()}, minima=minima,
                per_class={k: v.tolist() for k, v in support.items()})

def build_dataset(source, folder, dataset, cfg):
    """生成一个数据集的所有固定折和可复查的统计报告"""
    y, eligible, excluded, classes = source_data(source, cfg)
    names = [c["name"] for c in classes["columns"]]
    pools, swaps = partition(y, eligible, SPEC["outer_seed"], cfg["same_image_rows"])
    totals = [len(eligible)] + [len(pools[k]) for k in ("dev", "query", "gallery")]
    require(totals == cfg["counts"]["eligible_dev_query_gallery"], "固定测试集规模与方案不符")
    folder.mkdir()
    np.save(folder / "labels_task.npy", y, allow_pickle=False)
    write_json(folder / "classes.json", classes)
    write_json(folder / "protocol.json", dict(
        version="v2", dataset=dataset, title=cfg["title"], index_space="global row_index, zero based",
        text_kind=cfg["text_kind"], source_sha256=cfg["source_sha256"], base_sha256=cfg["base_sha256"],
        outer_seed=SPEC["outer_seed"], inner_seed=SPEC["inner_seed"], plan_sha256=SPEC["plan_sha256"],
        partition="rarest positive, column tie break, Q10/G30/D60, same-image exact-label swaps",
        scoring="v2 scopes; no model scores generated"))
    write_json(folder / "excluded_rows.json", dict(reason="empty_after_removing_parent_labels",
                                                  rows=excluded.tolist()))
    report = dict(eligible=len(eligible), excluded_empty=len(excluded), same_image_rows=cfg["same_image_rows"],
                  outer_swaps=swaps, folds={})
    digests = {}
    for number, letter in enumerate(cfg["groups"], start=1):
        arrays, changes = make_fold(y, pools, eligible, names, cfg, letter)
        stats = check_counts(y, arrays, cfg["counts"], number)
        report["folds"][letter] = dict(stats, inner_swaps=changes)
        np.savez_compressed(folder / f"fold_{number}.npz", **arrays)
        digests[str(number)] = signature(arrays)
    minima = np.min([f["minima"] for f in report["folds"].values()], axis=0).tolist()
    require(minima == cfg["counts"]["minimum"], "最低覆盖量与方案不符")
    report["minimum"] = minima
    write_json(folder / "report.json", report)
    return dict(labels=signature({"labels": y}), classes=identity(classes), folds=digests,
                metadata={file.name: sha(file) for file in sorted(folder.glob("*.json"))})


def build(source, target):
    """校验完所有数据后一次性发布到新目录"""
    source, target = Path(source).resolve(), Path(target).resolve()
    require(not target.exists() and source not in target.parents, "请指定不存在且位于旧数据之外的目录")
    manifest = dict(version="v2", spec=identity(SPEC), datasets={})
    with TemporaryDirectory(dir=target.parent, prefix=".v2-build-") as tmp:
        staging = Path(tmp) / "indexes"
        staging.mkdir()
        for dataset, cfg in DATASETS.items():
            manifest["datasets"][dataset] = build_dataset(source/dataset, staging/dataset, dataset, cfg)
        write_json(staging / "manifest.json", manifest)
        require(identity(manifest) == read_json(HERE / "release.json")["manifest_id"], "重建结果与正式版本不一致")
        staging.rename(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE.parent / "gzsl_splits")
    parser.add_argument("--output", type=Path, default=INDEX)
    args = parser.parse_args()
    print(build(args.source, args.output))
