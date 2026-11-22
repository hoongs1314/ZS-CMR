import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATASETS = { 'mirflickr': (22483, 24), 'coco2017': (122218, 80), 'nuswide': (190421, 21) }


def sha(path):
	h = hashlib.sha256()
	with Path(path).open('rb') as f:
		for block in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(block)
	return h.hexdigest()


def write_json(path, value):
	Path(path).write_text(json.dumps(value, ensure_ascii = False, indent = 2, allow_nan = False), encoding = 'utf-8')


def positions(rows, wanted):
	rows = np.asarray(rows);
	wanted = np.asarray(wanted)
	if rows.ndim != 1 or len(np.unique(rows)) != len(rows): raise ValueError('重复或无效样本编号')
	order = np.argsort(rows);
	at = np.searchsorted(rows[order], wanted)
	if np.any(at >= len(rows)) or not np.array_equal(rows[order[at]], wanted): raise ValueError('连续特征缺少固定样本')
	return order[at]


def normalize(values):
	values = np.asarray(values)
	if values.ndim != 2 or values.dtype.kind != 'f' or not np.isfinite(values).all():
		raise ValueError('必须提供有限浮点连续特征，不能提供二值码')
	norm = np.linalg.norm(values, axis = 1, keepdims = True)
	if np.any(norm == 0): raise ValueError('零范数特征')
	return np.asarray(values / norm, dtype = np.float32)


def load_features(source, split):
	"""支持原始NPZ及逐模态NPY；按实际row id重排，完全忽略历史码字段。"""
	source = Path(source);
	q, g = split['query'], split['gallery']
	result = { };
	files = []
	if source.is_file():
		files = [source]
		with np.load(source, allow_pickle = False) as z:
			for subset, wanted in [('query', q), ('gallery', g)]:
				rows = z[subset + '_rows']
				if not np.array_equal(np.sort(rows), np.sort(wanted)): raise ValueError('特征样本集与固定划分不符')
				at = positions(rows, wanted)
				for mod in ['image', 'text']:
					value = z[subset + '_' + mod + '_embeddings']
					if len(value) != len(rows): raise ValueError('样本编号与特征行数不符')
					result[subset + '_' + mod] = normalize(value[at])
	else:
		rowfile = source / 'rows.npy'
		if not rowfile.exists(): rowfile = source / 'row_indices.npy'
		rows = np.load(rowfile, allow_pickle = False);
		files = [rowfile]
		if not np.array_equal(np.sort(rows), np.sort(split['eligible'])): raise ValueError('全量特征样本集不符')
		for mod in ['image', 'text']:
			file = source / (mod + '.npy');
			files.append(file);
			value = np.load(file, mmap_mode = 'r', allow_pickle = False)
			if len(value) != len(rows): raise ValueError('特征长度不符')
			for subset, wanted in [('query', q), ('gallery', g)]: result[subset + '_' + mod] = normalize(
				value[positions(rows, wanted)]
				)
	if len({ x.shape[1] for x in result.values() }) != 1: raise ValueError('图文连续空间维度不一致')
	return result, files


def fixed_split(splits, dataset, fold):
	splits = Path(splits);
	labels = np.load(splits / 'labels_task.npy', allow_pickle = False)
	with np.load(splits / f'fold_{fold}.npz', allow_pickle = False) as z: split = dict(z)
	n, c = DATASETS[dataset];
	train, q, g = [split[k] for k in ['train', 'query', 'gallery']]
	s, u = split['seen_columns'], split['unseen_columns']
	assert labels.shape[1] == c and len(split['eligible']) == n
	assert len(train) == 5000 and len(q) == 4000 and len(g) == n - 4000
	assert all(len(np.unique(v)) == len(v) for v in [train, q, g, split['eligible']])
	assert np.array_equal(np.sort(np.r_[s, u]), np.arange(c))
	assert not np.intersect1d(train, q).size and not np.intersect1d(q, g).size
	assert np.isin(train, g).all() and np.array_equal(np.sort(np.r_[q, g]), np.sort(split['eligible']))
	assert np.isin(labels, [0, 1]).all() and labels[split['eligible']].any(1).all()
	assert not labels[train][:, u].any() and labels[train][:, s].any(0).all()
	assert labels[q][:, u].any(1).sum() == 2000
	return labels, split
