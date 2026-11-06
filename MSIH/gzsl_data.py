"""现有 MSIH 特征和全局行号划分的读取、核验。"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class FeatureDataset(Dataset):
    def __init__(self, root, rows, labels):
        self.root = Path(root)
        self.rows = np.asarray(rows, dtype=np.int64)
        self.labels = labels
        self.files = [self.root / "features" / f"{int(row):08d}.npy" for row in self.rows]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = int(self.rows[index])
        item = np.load(self.files[index], allow_pickle=True).item()
        require(int(item["row_index"]) == row, f"row_index mismatch: {self.files[index]}")
        tensors = []
        for key, shape in (("image_attn", (1, 144, 512)), ("text_attn", (1, 96, 512)),
                           ("image_feat", (1, 512)), ("text_feat", (1, 512))):
            value = item[key]
            require(value.shape == shape and value.dtype == np.float32,
                    f"{self.files[index]}: invalid {key} shape/dtype")
            require(np.isfinite(value).all(), f"{self.files[index]}: nonfinite {key}")
            tensors.append(torch.from_numpy(value).squeeze(0))
        label = np.asarray(item["label"]).reshape(-1)
        require(np.array_equal(label, self.labels[row]), f"{self.files[index]}: label mismatch")
        return (*tensors, torch.from_numpy(label.astype(np.float32)), index)


def load_bundle(features, splits, fold):
    root, split_root = Path(features).resolve(), Path(splits).resolve()
    report = json.loads((root / "report.json").read_text())
    require(report.get("status") == "complete",
            f"Feature extraction is not complete: {root / 'report.json'}")
    meta = json.loads((root / "metadata.json").read_text())
    for name in ("classes.json", "protocol.json", "labels_task.npy", f"fold_{fold}.npz"):
        expected = meta["split_sha256"][name]
        require(digest(split_root / name) == expected, f"Split fingerprint mismatch: {name}")
        if name != "labels_task.npy":
            require(digest(root / "splits" / name) == expected, f"Copied split mismatch: {name}")
    protocol = json.loads((split_root / "protocol.json").read_text())
    labels = np.load(split_root / "labels_task.npy", allow_pickle=False)
    require(labels.ndim == 2 and np.isin(labels, [0, 1]).all(), "Labels must be a binary matrix")
    classes = json.loads((split_root / "classes.json").read_text())
    require(labels.shape[1] == len(classes["columns"]), "Class count mismatch")
    with np.load(split_root / f"fold_{fold}.npz", allow_pickle=False) as archive:
        split = {key: archive[key].copy() for key in archive.files}
    for key in ("train", "query", "gallery", "eligible", "seen_columns", "unseen_columns"):
        values = split[key]
        require(values.ndim == 1 and np.issubdtype(values.dtype, np.integer), f"Invalid {key}")
        require(len(np.unique(values)) == len(values), f"Duplicate indices in {key}")
        upper = labels.shape[1] if key.endswith("_columns") else len(labels)
        require(len(values) > 0 and values.min() >= 0 and values.max() < upper, f"Invalid {key} range")
    train, query, gallery = (split[k] for k in ("train", "query", "gallery"))
    eligible = split["eligible"]
    seen, unseen = split["seen_columns"], split["unseen_columns"]
    require(not np.intersect1d(seen, unseen).size, "Seen/unseen class overlap")
    require(np.array_equal(np.union1d(seen, unseen), np.arange(labels.shape[1])), "Class partition incomplete")
    require(not np.intersect1d(query, gallery).size, "Query/gallery overlap")
    require(not np.intersect1d(train, query).size, "Training/query overlap")
    require(np.isin(train, gallery).all(), "Training must be included in gallery")
    require(np.array_equal(np.union1d(query, gallery), np.sort(eligible)), "Gallery coverage mismatch")
    require(not labels[train][:, unseen].any(), "Unseen labels leaked into training")
    require(labels[train][:, seen].any(axis=0).all(), "Missing seen class in training")
    require(labels[eligible].any(axis=1).all(), "Unlabeled eligible sample")
    require(len(train) == protocol["train_size"], "Training size mismatch")
    query_seen = labels[query][:, seen].any(axis=1)
    query_unseen = labels[query][:, unseen].any(axis=1)
    require(int((~query_unseen).sum()) == protocol["queries_per_pool"]
            and int(query_unseen.sum()) == protocol["queries_per_pool"], "Query pool count mismatch")
    expected_groups = {
        "query_seen_only": query[query_seen & ~query_unseen],
        "query_unseen_only": query[query_unseen & ~query_seen],
        "query_mixed": query[query_seen & query_unseen],
        "query_with_unseen": query[query_unseen],
    }
    for key, expected in expected_groups.items():
        require(np.array_equal(np.sort(split[key]), np.sort(expected)), f"{key} mismatch")
    # 文件名对应原始全局行号；不以目录排序后的位置作为样本编号。
    available = {}
    for path in (root / "features").iterdir():
        if path.suffix == ".npy":
            require(not path.is_symlink(), f"Feature symlink is unsupported: {path}")
            available[path.name] = path.stat().st_size
    missing = [int(row) for row in eligible if available.get(f"{int(row):08d}.npy", 0) <= 0]
    require(not missing, f"Missing/empty features: {missing[:10]} (total {len(missing)})")
    require(len(eligible) == meta["eligible_count"], "Eligible count mismatch")
    fingerprint = {"metadata": digest(root / "metadata.json"),
                   "fold": digest(split_root / f"fold_{fold}.npz"),
                   "labels": digest(split_root / "labels_task.npy")}
    return root, labels, split, meta, fingerprint


def check_features(root, labels, split, full=False):
    rows = np.sort(split["eligible"])
    if not full:
        rows = np.unique(np.concatenate([
            values[np.linspace(0, len(values) - 1, min(32, len(values)), dtype=int)]
            for values in (split["train"], split["query"], split["gallery"])
        ]))
    dataset = FeatureDataset(root, rows, labels)
    for index in range(len(dataset)):
        dataset[index]
        if full and (index + 1) % 10000 == 0:
            print(f"Checked {index + 1}/{len(dataset)} features", flush=True)
    return {"eligible": len(split["eligible"]), "train": len(split["train"]),
            "query": len(split["query"]), "gallery": len(split["gallery"]),
            "decoded_feature_files": len(dataset), "full_feature_check": full}
