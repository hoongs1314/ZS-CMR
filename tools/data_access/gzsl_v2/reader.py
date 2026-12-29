"""只读加载 v2 索引及其对应的原始图文或冻结全局特征"""
from dataclasses import dataclass
from itertools import islice
import json
from pathlib import Path

import numpy as np

from .common import DATASETS, HERE, INDEX, SPEC, identity, read_json, read_npz, require, sha, signature


def _registry(root):
    """核对发行清单和随代码冻结的基准"""
    manifest = read_json(Path(root) / "manifest.json")
    require(manifest["version"] == "v2" and manifest["spec"] == identity(SPEC), "协议或配置不匹配")
    require(identity(manifest) == read_json(HERE / "release.json")["manifest_id"], "非正式 v2 清单")
    return manifest["datasets"]


def load_fold(dataset, fold, root=INDEX):
    """返回全局任务标签和指定折的外层及内层全局索引"""
    config = DATASETS[dataset]
    require(fold in range(1, len(config["groups"]) + 1), f"{dataset} 折号无效")
    expected = _registry(root)[dataset]
    folder = Path(root) / dataset
    labels = np.load(folder / "labels_task.npy", mmap_mode="r", allow_pickle=False)
    require(signature({"labels": labels}) == expected["labels"], "标签内容不匹配")
    require(identity(read_json(folder / "classes.json")) == expected["classes"], "标签映射不匹配")
    split = read_npz(folder / f"fold_{fold}.npz")
    require(signature(split) == expected["folds"][str(fold)], "折索引签名不匹配")
    for values in split.values():
        values.flags.writeable = False
    return labels, split


def validate_release(root=INDEX):
    """验证全部折和随附的映射及统计文件"""
    registry = _registry(root)
    summary = {}
    for dataset, config in DATASETS.items():
        folder = Path(root) / dataset
        for name, digest in registry[dataset]["metadata"].items():
            require(sha(folder / name) == digest, f"{dataset}/{name} 文件校验失败")
        summary[dataset] = []
        for fold in range(1, len(config["groups"]) + 1):
            _, s = load_fold(dataset, fold, root)
            summary[dataset].append({key: len(s[key]) for key in (
                "train", "query", "gallery", "inner_train", "inner_query", "inner_gallery")})
    return summary


def evaluation_view(split, scope="unseen_semantics"):
    """返回计分用的查询行号、候选行号和相关性标签列"""
    # 只在计分时选取查询和标签列 主结果使用相同的完整候选排序
    q, g, c = {
        "seen_semantics": ("query_with_seen", "gallery", "seen_columns"),
        "unseen_semantics": ("query_with_unseen", "gallery", "unseen_columns"),
        "pure_unseen": ("query_unseen_only", "gallery", "unseen_columns"),
        "mixed_unseen_semantics": ("query_mixed", "gallery", "unseen_columns"),
        "pure_seen": ("query_seen_only", "gallery", "seen_columns"),
        "traditional": ("query_unseen_only", "gallery_unseen_only", "unseen_columns"),
        "extended": ("extended_query", "gallery", "unseen_columns"),
        "inner": ("inner_query", "inner_gallery", "heldout_columns"),
        "inner_seen": ("inner_query_with_seen", "inner_gallery", "inner_seen_columns"),
    }[scope]
    return split[q], split[g], split[c]


def _row_ids(rows):
    """核验全局行号的形状与唯一性"""
    ids = np.asarray(rows)
    require(ids.ndim == 1 and ids.dtype.kind in "iu" and len(np.unique(ids)) == len(ids)
            and (ids >= 0).all(), "全局行号无效或重复")
    return ids


def load_pairs(dataset, base, rows, root=INDEX):
    """按所给行号顺序返回图片路径及其完整任务文本"""
    rows = _row_ids(rows)
    _, first = load_fold(dataset, 1, root)
    require(np.isin(rows, first["eligible"]).all(), "图文行号不在 v2 有效样本内")
    return read_pairs(dataset, base, rows)


def read_pairs(dataset, base, rows):
    """按已经过各自协议校验的行读取同一份原始图文"""
    config = DATASETS[dataset]
    base = Path(base)
    hashes = config["base_sha256"]
    require(sha(base / "samples.jsonl") == hashes["samples.jsonl"], "图像清单与划分来源不一致")
    text_hash = sha(base / "texts.jsonl")
    # 已核实旧 NUS 文本在完整 539296 行后追加了重复尾段 仅接受原件或其完整前缀
    allowed = {hashes["texts.jsonl"]}
    line_count = None
    if dataset == "nuswide":
        allowed.add("85b3055f46aef8f9f20555769146529cca266fecd3c13599a5f790e40b29d869")
        line_count = 539296
    require(text_hash in allowed, "文本清单与划分来源不一致")
    wanted = set(rows.tolist())
    samples, links = {}, {}
    with (base / "samples.jsonl").open(encoding="utf-8") as stream:
        for i, line in enumerate(stream):
            if i not in wanted:
                continue
            item = json.loads(line)
            require(item["row_index"] == i, "样本全局行号错位")
            samples[i] = item
            for key in item["text_ids"]:
                require(key not in links, "同一文本 ID 被重复引用")
                links[key] = i
    require(len(samples) == len(wanted), "缺少样本行")
    # COCO 描述顺序以 samples 中的 text_ids 为准 其他数据只选协议指定的标签文本
    texts = {}
    with (base / "texts.jsonl").open(encoding="utf-8") as stream:
        for line in islice(stream, line_count):
            item = json.loads(line)
            key = item["text_id"]
            if key in links and item["kind"] == config["text_kind"]:
                require(samples[links[key]]["sample_id"] == item["sample_id"] and key not in texts,
                        f"图文绑定冲突 {key}")
                texts[key] = item["text"]
    pairs = []
    for i in rows:
        sample = samples[i]
        keys = [key for key in sample["text_ids"] if key in texts]
        require(len(keys) == (len(sample["text_ids"]) if dataset == "coco2017" else 1)
                and any(texts[key].strip() for key in keys), f"任务文本不完整 {i}")
        pairs.append(dict(row_index=int(i), sample_id=sample["sample_id"], original_id=sample["original_id"],
                          image_path=sample["image_path"], text_ids=keys, texts=[texts[key] for key in keys]))
    return pairs


@dataclass
class GlobalFeatures:
    """全局编号与紧凑特征矩阵之间的只读映射"""
    image: np.ndarray
    text: np.ndarray
    positions: np.ndarray

    def take(self, rows):
        """按输入顺序读取图文特征 支持按批取数"""
        ids = _row_ids(rows)
        require((ids < len(self.positions)).all() and (self.positions[ids] >= 0).all(), "行号不在 v2 范围")
        pos = self.positions[ids]
        return self.image[pos], self.text[pos]


def open_features(dataset, folder, root=INDEX):
    """按全局行号和标签映射打开已有 CLIP 全局缓存"""
    folder = Path(folder)
    labels, split = load_fold(dataset, 1, root)
    report = read_json(folder / "report.json")
    require(report["status"] == "complete" and report["dataset"] == dataset, "特征未完成或数据集不符")
    rows = _row_ids(np.load(folder / "row_indices.npy", allow_pickle=False))
    eligible = split["eligible"]
    # 旧缓存可含被剔除的 889 条 MIRFlickr 样本 只给 v2 有效行建立位置
    pos = np.full(len(labels), -1, dtype=np.int64)
    require((rows < len(labels)).all(), "缓存行号越界")
    pos[rows] = np.arange(len(rows))
    require((pos[eligible] >= 0).all(), "缓存缺少 v2 有效行")
    valid = np.zeros(len(labels), dtype=bool)
    valid[eligible] = True
    pos[~valid] = -1
    old = read_json(folder / "classes.json")["columns"]
    new = read_json(Path(root) / dataset / "classes.json")["columns"]
    names = [c["name"] for c in old]
    columns = [names.index(c["name"]) for c in new]
    cached = np.load(folder / "labels.npy", mmap_mode="r", allow_pickle=False)
    require(cached.shape == (len(rows), len(old)) and
            np.array_equal(cached[np.ix_(pos[eligible], columns)], labels[eligible]), "特征和任务标签未对齐")
    image, text = [np.load(folder / name, mmap_mode="r", allow_pickle=False)
                   for name in ("image.npy", "text.npy")]
    require(image.shape == text.shape == (len(rows), 512) and image.dtype == text.dtype == np.float32,
            "CLIP 全局缓存规格不符")
    return GlobalFeatures(image, text, pos)
