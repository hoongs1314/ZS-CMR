"""固定划分按数组内容校验，文件封装及机器路径不参与数据身份。"""
import hashlib
from pathlib import Path

import numpy as np


from tools.data_access.gzsl_v2.common import sha, require, read_json
from tools.data_access.gzsl_v2.reader import load_fold
from tools.runtime.config import folds_for, split_dir, PROTOCOL
from . import gzsl_v1


def array_sha(value):
	return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def fixed_split(directory, dataset, fold, *, protocol=PROTOCOL):
	"""从签名校验后的同一发行包读取指定折"""
	directory = Path(directory).resolve()
	require(directory.name == dataset, "请传入发行包中的对应数据集目录")
	folds_for(dataset, [fold], protocol=protocol)
	if protocol == "v1":
		return gzsl_v1.load_fold(directory, dataset, fold)
	labels, split = load_fold(dataset, fold, directory.parent)
	validate_split(split, labels, protocol=protocol)
	return labels, split


def validate_split(split, labels, *, protocol=PROTOCOL):
	"""检查外层与内层的集合隔离及监督范围"""
	if protocol == "v1":
		return gzsl_v1.validate(split, labels)
	require(protocol == "v2", "未知协议")
	for inner in (False, True):
		prefix = "inner_" if inner else ""
		t, g, s = [split[prefix + k] for k in ("train", "gallery", "seen_columns")]
		q = split["inner_query_all" if inner else "query"]
		u = split["heldout_columns" if inner else "unseen_columns"]
		total = split["train" if inner else "eligible"]
		dev = split[prefix+"dev"]
		parts = np.concatenate([dev, q, g])
		require(np.array_equal(np.sort(parts), np.sort(total)) and len(np.unique(parts)) == len(parts),
		        "训练候选、查询及候选库必须互斥并完整覆盖")
		cols = split["seen_columns"] if inner else np.arange(labels.shape[1])
		require(np.array_equal(np.sort(np.r_[s,u]), np.sort(cols)), "已见和保留列划分错误")
		unseen = labels[dev][:,u].any(1)
		require(np.array_equal(np.sort(t),np.sort(dev[~unseen])) and labels[t][:,s].any(0).all(),
		        "训练集必须恰好为候选池内的全部纯已见样本")
		require(np.array_equal(np.sort(split[prefix+"excluded"]), np.sort(dev[unseen])), "排除集不符")
		for suffix, columns in (("with_seen",s),("with_unseen",u)):
			key = "inner_query" if inner and suffix == "with_unseen" else prefix + "query_" + suffix
			require(np.array_equal(np.sort(split[key]), np.sort(q[labels[q][:,columns].any(1)])), key)
	require(np.array_equal(np.sort(split["extended_query"]),np.sort(np.r_[split["query_with_unseen"],split["excluded"]])), "扩展查询不符")
	return tuple(split[k] for k in ("train","query","gallery","seen_columns","unseen_columns"))


def validate_splits(p, ds, *, protocol=PROTOCOL):
	"""验证全折并返回全局标签和实际文件指纹"""
	from .catalog import dataset_shapes
	p = Path(p)
	records = {}
	for f in folds_for(ds, protocol=protocol):
		y, split = fixed_split(p, ds, f, protocol=protocol)
		name = f"fold_{f}.npz"
		records[name] = sha(p / name)
	rows = np.sort(split["eligible"])
	shape = dataset_shapes(protocol)[ds]
	require((len(y),len(rows),y.shape[1]) == shape and y[rows].any(1).all(), "任务样本或标签数量不符")
	records.update({n: sha(p/n) for n in ("classes.json","labels_task.npy")})
	return y, rows, records


def validate_directory(dataset, directory):
	"""校验指定数据集的全部正式折"""
	validate_splits(directory, dataset)


def cache_columns(dataset, classes):
	"""按名称投影冻结缓存的列 避免将父标签当作监督"""
	names = [c["name"] for c in classes["columns"]]
	current = read_json(split_dir(dataset) / "classes.json")["columns"]
	require(len(names)==len(set(names)), "缓存类别重名")
	return np.array([names.index(c["name"]) for c in current])


def load_pairs(dataset, base, rows, root):
	"""从当前协议验证过的有效样本中读取图文"""
	from .gzsl_v2.reader import read_pairs, _row_ids
	rows = _row_ids(rows)
	_, split = fixed_split(Path(root) / dataset, dataset, 1)
	require(np.isin(rows, split["eligible"]).all(), "图文行号不在当前协议的有效样本内")
	return read_pairs(dataset, base, rows)
