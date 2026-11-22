"""固定划分按数组内容校验，文件封装及机器路径不参与数据身份。"""
import hashlib
import json
from pathlib import Path

import numpy as np


def array_sha(value):
	return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def validate_content(dataset, labels, classes, folds):
	registry = Path(__file__).resolve().parents[2] / "config/fixed_splits.json"
	expected = json.loads(registry.read_text(encoding = "utf-8"))[dataset]
	if array_sha(labels) != expected["labels"] or classes != expected["classes"]:
		raise ValueError(f"{dataset}: 标签或类别映射与固定基准不同")
	for number, arrays in folds.items():
		actual = { key: array_sha(value) for key, value in arrays.items() }
		if actual != expected["folds"][str(number)]:
			raise ValueError(f"{dataset}: 第 {number} 折索引与固定基准不同")


def validate_directory(dataset, directory):
	directory = Path(directory)
	labels = np.load(directory / "labels_task.npy", allow_pickle = False)
	classes = json.loads((directory / "classes.json").read_text(encoding = "utf-8"))
	folds = { }
	for number in (1, 2, 3):
		with np.load(directory / f"fold_{number}.npz", allow_pickle = False) as data:
			folds[number] = { key: data[key] for key in data.files }
	validate_content(dataset, labels, classes, folds)


def sha(path):
	h = hashlib.sha256()
	with Path(path).open('rb') as f:
		for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
			h.update(b)
	return h.hexdigest()


def validate_splits(p, ds):
	from .catalog import DATASETS
	validate_directory(ds, p)
	full, count, classes = DATASETS[ds]
	y = np.load(p / 'labels_task.npy', mmap_mode = 'r', allow_pickle = False)
	if y.shape != (full, classes):
		raise ValueError(f'{ds}: labels shape {y.shape}')
	records = { }
	for f in (1, 2, 3):
		with np.load(p / f'fold_{f}.npz', allow_pickle = False) as z:
			t, q, g, e, s, u = [z[k] for k in ('train', 'query', 'gallery', 'eligible', 'seen_columns', 'unseen_columns')]
		for a in (t, q, g, e):
			if a.ndim != 1 or not np.issubdtype(a.dtype, np.integer) or len(np.unique(a)) != len(a) or np.any(
					a < 0
					) or np.any(a >= full):
				raise ValueError('Invalid or duplicate global row IDs')
		if (len(t), len(q), len(e)) != (5000, 4000, count):
			raise ValueError('Fixed split size mismatch')
		if np.intersect1d(t, q).size or np.intersect1d(q, g).size or not np.isin(t, g).all() or not np.array_equal(
				np.union1d(q, g), np.sort(e)
				):
			raise ValueError('Train/query/gallery overlap or coverage mismatch')
		if np.intersect1d(s, u).size or not np.array_equal(np.union1d(s, u), np.arange(classes)):
			raise ValueError('Class partition mismatch')
		if y[t][:, u].any() or not y[t][:, s].any(1).all() or y[q][:, u].any(1).sum() != 2000:
			raise ValueError('Seen/unseen split mismatch')
		records[f'fold_{f}.npz'] = sha(p / f'fold_{f}.npz')
	records.update({ n: sha(p / n) for n in ('classes.json', 'labels_task.npy') })
	return y, np.sort(e), records


def validate_split(split, labels):
	train, query, gallery = [split[k] for k in ("train", "query", "gallery")]
	seen, unseen = split["seen_columns"], split["unseen_columns"]
	if len(train) != 5000 or len(query) != 4000:
		raise ValueError("当前入口只接受固定 5000/4000 三折协议")
	if len(np.unique(train)) != len(train) or len(np.unique(query)) != len(query) or len(np.unique(gallery)) != len(
			gallery
			):
		raise ValueError("索引含重复样本")
	if np.intersect1d(train, query).size or np.intersect1d(query, gallery).size:
		raise ValueError("训练/查询/候选隔离失败")
	if not np.isin(train, gallery).all() or not np.array_equal(
			np.sort(np.r_[query, gallery]), np.sort(split["eligible"])
			):
		raise ValueError("候选库须为全部样本去掉查询，且包含训练样本")
	if labels[train][:, unseen].any() or not labels[train][:, seen].any(0).all():
		raise ValueError("训练包含未见标签，或未覆盖全部已见类别")
	if not np.isin(labels, [0, 1]).all() or not labels[split["eligible"]].any(1).all():
		raise ValueError("完整任务标签必须是非空多标签 0/1")
	if not np.array_equal(np.sort(np.r_[seen, unseen]), np.arange(labels.shape[1])):
		raise ValueError("已见/未见类别列不构成完整划分")
	return train, query, gallery, seen, unseen
