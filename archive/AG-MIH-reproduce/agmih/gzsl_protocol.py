"""项目第14节的固定索引读取与核验；本模块不生成或重抽任何划分。"""
import hashlib
import json
from pathlib import Path

import numpy as np

DATASETS = {"nuswide": (190421, 21), "coco2017": (122218, 80), "mirflickr": (22483, 24)}
LOCK_PATH = Path(__file__).resolve().parents[1] / "configs" / "protocol_lock.json"
FIXED_FILES = ("classes.json", "labels_task.npy", "protocol.json", "report.json",
               "fold_1.npz", "fold_2.npz", "fold_3.npz")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_protocol(dataset, splits, fold):
    require(dataset in DATASETS and fold in (1, 2, 3), "数据集或折编号无效")
    root = Path(splits)
    lock = read_json(LOCK_PATH)["datasets"][dataset]
    actual = {name: digest(root / name) for name in FIXED_FILES}
    accepted = [lock["files_sha256"], *lock.get("verified_equivalent_files_sha256", [])]
    require(actual in accepted, "固定划分文件 SHA-256 不一致；禁止静默替换或重生成")
    protocol, classes = read_json(root / "protocol.json"), read_json(root / "classes.json")
    report = read_json(root / "report.json")
    labels = np.load(root / "labels_task.npy", allow_pickle=False)
    with np.load(root / f"fold_{fold}.npz", allow_pickle=False) as archive:
        split = {key: archive[key] for key in archive.files}
    n, c = DATASETS[dataset]
    require(report["status"] == "complete" and report["eligible_samples"] == n, "候选数据规模不符")
    require(labels.ndim == 2 and labels.shape[1] == c and np.isin(labels, [0, 1]).all(), "任务标签无效")
    require([x["column"] for x in classes["columns"]] == list(range(c)), "类别列映射无效")
    for name, values in split.items():
        limit = c if name.endswith("_columns") else len(labels)
        require(values.ndim == 1 and np.issubdtype(values.dtype, np.integer), f"无效索引：{name}")
        require(len(values) == len(np.unique(values)) and ((values >= 0) & (values < limit)).all(), f"索引重复或越界：{name}")
    train, query, gallery, eligible = (split[k] for k in ("train", "query", "gallery", "eligible"))
    seen, unseen = split["seen_columns"], split["unseen_columns"]
    require(len(train) == 5000 and len(query) == 4000 and len(gallery) == n - 4000 and len(eligible) == n, "固定样本数量不符")
    require(not np.intersect1d(seen, unseen).size and np.array_equal(np.union1d(seen, unseen), np.arange(c)), "类别划分不完整")
    require(not np.intersect1d(train, query).size and not np.intersect1d(query, gallery).size, "训练/查询/检索库隔离失败")
    require(np.isin(train, gallery).all() and np.array_equal(np.union1d(query, gallery), eligible), "检索库需完整且包含训练样本")
    require(not labels[train][:, unseen].any() and labels[train][:, seen].any(axis=0).all(), "训练含未见标签或缺少已见类别")
    require(labels[eligible].any(axis=1).all(), "候选样本缺少任务标签")
    qs, qu = labels[query][:, seen].any(1), labels[query][:, unseen].any(1)
    require(int((qs & ~qu).sum()) == 2000 and int(qu.sum()) == 2000, "查询池数量不符")
    for prefix, rows in (("query", query), ("gallery", gallery)):
        s, u = labels[rows][:, seen].any(1), labels[rows][:, unseen].any(1)
        for suffix, mask in (("seen_only", s & ~u), ("unseen_only", u & ~s), ("mixed", s & u)):
            require(np.array_equal(split[f"{prefix}_{suffix}"], rows[mask]), f"{prefix}_{suffix} 归属不符")
    require(np.array_equal(split["query_with_unseen"], query[qu]), "含未见查询索引不符")
    return {"dataset": dataset, "fold": fold, "labels": labels, "split": split,
            "protocol": protocol, "classes": classes, "sha256": actual,
            "base_sha256": {**protocol["sources_sha256"], **lock.get("text_source_sha256", {})},
            "split_seed": protocol["fold_seeds"][fold-1]}


def load_base(base, bundle):
    """固定文件哈希同时锁定样本顺序、ID、文本及源标签，不相信机器上的旧绝对路径。"""
    base = Path(base)
    expected = bundle["base_sha256"]
    for name, value in expected.items():
        require(digest(base / name) == value, f"基础数据与固定划分不一致：{name}")
    eligible = set(bundle["split"]["eligible"].tolist())
    samples, ids = {}, set()
    count = 0
    with (base / "samples.jsonl").open(encoding="utf-8") as stream:
        for row, line in enumerate(stream):
            item = json.loads(line)
            require(item["row_index"] == row and item["sample_id"] not in ids, "样本行号或 ID 错误")
            ids.add(item["sample_id"])
            if row in eligible:
                samples[row] = item
            count += 1
    require(count == len(bundle["labels"]), "基础样本行数不符")
    by_id = {item["sample_id"]: row for row, item in samples.items()}
    texts = {row: [] for row in samples}
    kind = bundle["protocol"]["text_kind"]
    if bundle["dataset"] == "nuswide":
        # 与已有公共特征工具一致，从锁定的1k标签矩阵和词表读取，避开无关raw_tags日志解析问题。
        vocabulary = read_json(base / "tag_vocabulary.json")
        tags = np.load(base / "tags_1k.npy", mmap_mode="r", allow_pickle=False)
        require(len(vocabulary) == len(set(vocabulary)) == 1000 and tags.shape == (len(bundle["labels"]), 1000), "NUS 1k词表或矩阵尺寸错误")
        for row, sample in samples.items():
            values = tags[row]
            require(np.isin(values, [0, 1]).all(), "NUS 1k标签矩阵非二值")
            text = " ".join(vocabulary[i] for i in np.flatnonzero(values))
            text_ids = [t for t in sample["text_ids"] if t.endswith(":tags_1k")]
            require(bool(text) and len(text_ids) == 1, f"NUS文本缺失或引用不唯一：{row}")
            texts[row].append({"text_id": text_ids[0], "sample_id": sample["sample_id"], "kind": kind, "text": text})
    else:
        with (base / "texts.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                row = by_id.get(item["sample_id"])
                if row is not None and item["kind"] == kind:
                    require(item["text_id"] in samples[row]["text_ids"], "文本引用与图像不匹配")
                    require(bool(item["text"].strip()), f"固定候选含空文本：{item['text_id']}")
                    texts[row].append(item)
    for row, records in texts.items():
        require(bool(records) and len({r["text_id"] for r in records}) == len(records), f"文本缺失或重复：{row}")
        if bundle["dataset"] != "coco2017":
            require(len(records) == 1, "标签文本每图应为一条")
    return samples, texts


def load_text_features(root, bundle, samples):
    root = Path(root)
    meta = read_json(root / "metadata.json")
    require(meta["status"] == "complete" and meta["dataset"] == bundle["dataset"], "文本特征未完成或数据集错误")
    require(meta["split_sha256"] == bundle["sha256"], "文本特征的划分版本不一致")
    require(meta["sources_sha256"] == bundle["base_sha256"], "文本特征的原始来源不一致")
    for name, value in meta["files_sha256"].items():
        require(digest(root / name) == value, f"文本特征文件校验失败：{name}")
    rows = np.load(root / "rows.npy", allow_pickle=False)
    ids = np.load(root / "sample_ids.npy", allow_pickle=False)
    features = np.load(root / "text.npy", mmap_mode="r", allow_pickle=False)
    require(np.array_equal(rows, bundle["split"]["eligible"]), "文本特征行号顺序不一致")
    require(ids.tolist() == [samples[int(row)]["sample_id"] for row in rows], "文本特征样本 ID 不一致")
    require(features.shape == (len(rows), meta["text_dim"]) and features.dtype == np.float32, "文本特征形状或类型错误")
    require(np.isfinite(features).all(), "文本特征含 NaN/Inf")
    positions = np.full(len(bundle["labels"]), -1, dtype=np.int64)
    positions[rows] = np.arange(len(rows))
    return features, positions, meta
