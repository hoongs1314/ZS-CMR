"""只读取固定数据与三折；不生成划分，不用未见真实样本拟合。"""
import sys
from pathlib import Path as _RuntimePath

sys.path.insert(
	0, str(
		next(p for p in _RuntimePath(__file__).resolve().parents if (p / '零样本跨模态检索固定实验指导方案.md').is_file())
		)
	)
from tools.runtime.config import settings
import hashlib
import json
from pathlib import Path
import numpy as np

DATASETS = { 'nuswide': (190421, 21), 'coco2017': (122218, 80), 'mirflickr': (22483, 24) }
ROOT = (settings()['processed'])


def sha(path):
	h = hashlib.sha256()
	with open(path, 'rb') as f:
		for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
			h.update(block)
	return h.hexdigest()


def array_sha(a):
	return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


class Dataset:
	def __init__(self, name, fold, features = None):
		self.name, self.fold = name, fold
		self.features = Path(features).expanduser().resolve() if features else ROOT / (name + '_clip_global')
		self.splits = ROOT / (name + '_splits')
		self.rows = np.load(self.features / 'row_indices.npy')
		self.labels_all = np.load(self.splits / 'labels_task.npy')
		self.labels = np.load(self.features / 'labels.npy')
		self.image = np.load(self.features / 'image.npy', mmap_mode = 'r')
		self.text = np.load(self.features / 'text.npy', mmap_mode = 'r')
		with np.load(self.splits / f'fold_{fold}.npz') as z:
			self.split = { k: z[k] for k in z.files }
		assert np.all(np.diff(self.rows) > 0)
		assert np.array_equal(self.labels, self.labels_all[self.rows])
		n, c = DATASETS[name]
		assert self.labels.shape == (n, c)
		assert all(a.ndim == 2 and a.shape[0] == n and a.shape[1] > 0 for a in (self.image, self.text))
		self.input_dims = (self.image.shape[1], self.text.shape[1])
		report = json.loads((self.features / 'report.json').read_text(encoding = 'utf-8'))
		if report['status'] != 'complete':
			raise ValueError('特征未完成，不能训练')
		self.feature_info = report.get('feature_info')
		if self.feature_info is None:
			# 兼容已有 B/16 导出；新模型必须提供来源和真实维度。
			if features is not None or self.input_dims != (512, 512):
				raise ValueError('自定义特征需要 report.json 中的 feature_info')
			self.feature_info = dict(
				model = 'OpenAI CLIP ViT-B/16', input_dims = [512, 512],
				normalization = 'none', frozen = True
				)
		if tuple(self.feature_info['input_dims']) != self.input_dims:
			raise ValueError('特征元数据维度与数组不一致')
		assert np.array_equal(self.rows, np.sort(self.split['eligible']))
		assert self.image.dtype == self.text.dtype == np.float32
		for key in ('train', 'query', 'gallery'):
			rows = self.split[key];
			idx = np.searchsorted(self.rows, rows)
			assert np.array_equal(self.rows[idx], rows)
			setattr(self, key, idx)
		self.seen, self.unseen = self.split['seen_columns'], self.split['unseen_columns']
		assert len(self.train) == 5000 and len(self.query) == 4000 and len(self.gallery) == n - 4000
		assert not np.intersect1d(self.train, self.query).size
		assert not np.intersect1d(self.query, self.gallery).size
		assert np.isin(self.train, self.gallery).all()
		assert not self.labels[self.train][:, self.unseen].any()
		assert self.labels[self.train][:, self.seen].any(0).all()
		self.pools = [self.train[self.labels[self.train, c] > 0] for c in self.seen]

	def paired(self, anchors, rng):
		# 完整多标签保持不变；每次抽取一个正类作为这对图文的共享分类目标。
		target = np.array([rng.choice(np.flatnonzero(self.labels[i, self.seen])) for i in anchors])
		partners = np.array([rng.choice(self.pools[c]) for c in target])
		assert np.all(self.labels[anchors, self.seen[target]] > 0)
		assert np.all(self.labels[partners, self.seen[target]] > 0)
		return np.asarray(self.image[anchors]), np.asarray(self.text[partners]), target, partners


def preflight(output, datasets = None, features = None):
	expected = json.loads(Path(__file__).with_name('expected_splits.json').read_text())
	report = { 'datasets': { }, 'resampled': False }
	# 补实验只检查所选数据集，避免扫描无关大特征文件。
	for name in (DATASETS if datasets is None else datasets):
		feature_path = str(features).format(dataset = name) if features else None
		d = Dataset(name, 1, feature_path)
		hashes = { }
		upstream = json.loads((d.features / 'report.json').read_text())
		assert upstream['status'] == 'complete'
		for file in ('image.npy', 'text.npy', 'labels.npy', 'row_indices.npy', 'samples.jsonl'):
			hashes[str(d.features / file)] = sha(d.features / file)
			assert hashes[str(d.features / file)] == upstream['output_sha256'][file], file
		assert np.isfinite(d.image).all() and np.isfinite(d.text).all()
		assert array_sha(d.labels_all) == expected[name]['labels']
		classes = json.loads((d.splits / 'classes.json').read_text())
		assert classes == expected[name]['classes']
		samples = { x['row_index']: x['sample_id'] for x in
								map(json.loads, (ROOT / (name + '_base') / 'samples.jsonl').open()) }
		compact = [json.loads(line) for line in (d.features / 'samples.jsonl').open()]
		assert len(compact) == len(d.rows)
		assert all(
			x['offset'] == i and x['row_index'] == int(d.rows[i]) and x['sample_id'] == samples[int(d.rows[i])] for i, x in
			enumerate(compact)
			)
		folds = []
		for fold in (1, 2, 3):
			v = Dataset(name, fold, feature_path)
			assert { k: array_sha(a) for k, a in v.split.items() } == expected[name]['folds'][str(fold)]
			rows = v.rows[v.query];
			labels = v.labels_all[rows]
			s, u = labels[:, v.seen].any(1), labels[:, v.unseen].any(1)
			assert (~u).sum() == 2000 and u.sum() == 2000
			folds.append(
				dict(
					fold = fold, train = 5000, query = 4000, gallery = len(v.gallery),
					pure_seen = int((s & ~u).sum()), pure_unseen = int((~s & u).sum()), mixed = int((s & u).sum())
					)
				)
		for file in ('classes.json', 'labels_task.npy', 'fold_1.npz', 'fold_2.npz', 'fold_3.npz'):
			hashes[str(d.splits / file)] = sha(d.splits / file)
		report['datasets'][name] = dict(folds = folds, input_sha256 = hashes, features = d.feature_info)
		print(json.dumps({ 'preflight': name, 'passed': True }), flush = True)
	report['complete'] = True
	Path(output).write_text(json.dumps(report, indent = 2))
	return report


if __name__ == '__main__':
	import argparse

	p = argparse.ArgumentParser();
	p.add_argument('--output', required = True)
	preflight(p.parse_args().output)
