import hashlib
import json
from pathlib import Path
from tools.data_access.fixed_splits import fixed_split
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
from tools.data_access.catalog import DATASETS as SHAPES
DATASETS = {ds: shape[1:] for ds, shape in SHAPES.items()}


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
	subsets = [(k, split[k]) for k in ('train','query','gallery','excluded') if k in split]
	result = { };
	files = []
	if source.is_file():
		files = [source]
		with np.load(source, allow_pickle = False) as z:
			for subset, wanted in subsets:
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
			for subset, wanted in subsets: result[subset + '_' + mod] = normalize(
				value[positions(rows, wanted)]
				)
	if len({ x.shape[1] for x in result.values() }) != 1: raise ValueError('图文连续空间维度不一致')
	return result, files
