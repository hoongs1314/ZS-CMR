"""固定索引图文原始数据；NUS 使用既定 1k 标签文本，COCO 保留全部 captions。"""
import sys
from pathlib import Path as _RuntimePath

sys.path.insert(
	0, str(
		next(p for p in _RuntimePath(__file__).resolve().parents if (p / '零样本跨模态检索固定实验指导方案.md').is_file())
		)
	)
from tools.runtime.config import settings, dataset_paths
import json, hashlib
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

MEAN = (.48145466, .4578275, .40821073);
STD = (.26862954, .26130258, .27577711)


def digest(p):
	h = hashlib.sha256()
	with open(p, 'rb') as f:
		for b in iter(lambda: f.read(1048576), b''): h.update(b)
	return h.hexdigest()


def image_transform(train):
	spatial = [
		T.RandomResizedCrop(224, scale = (.8, 1.), interpolation = InterpolationMode.BICUBIC), T.RandomHorizontalFlip()
	] if train else [T.Resize(224, interpolation = InterpolationMode.BICUBIC), T.CenterCrop(224)]
	return T.Compose(spatial + [T.ToTensor(), T.Normalize(MEAN, STD)])


class Corpus:
	def __init__(self, dataset, fold, data_root = None):
		self.dataset = dataset;
		self.fold = fold;
		root = Path(data_root).expanduser() / 'processed' if data_root is not None else settings()['processed'];
		self.base = root / (dataset + '_base');
		self.splits = root / (dataset + '_splits')
		self.labels = np.load(self.splits / 'labels_task.npy');
		self.split = dict(np.load(self.splits / f'fold_{fold}.npz'))
		import sys
		sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'methods/papers/TZSHML'))
		# 当前复用 TZSHML 的固定划分检查；它只验证名单，不运行 TZSHML 的训练。
		from run_fixed_fold import validate_split
		self.train, self.query, self.gallery, self.seen, self.unseen = validate_split(self.split, self.labels)
		self.classes = [x['name'] for x in json.loads((self.splits / 'classes.json').read_text())['columns']]
		self.rows = np.sort(self.split['eligible']);
		needed = set(self.rows.tolist())
		self.samples = { s['row_index']: s for s in map(json.loads, (self.base / 'samples.jsonl').open()) if
										 s['row_index'] in needed }
		assert set(self.samples) == needed
		self.image_root = dataset_paths(dataset)['images'];
		self.texts = { }
		if dataset == 'nuswide':
			tags = np.load(self.base / 'tags_1k.npy', mmap_mode = 'r');
			vocab = json.loads((self.base / 'tag_vocabulary.json').read_text())
			assert len(vocab) == 1000
			for row, s in self.samples.items(): self.texts[row] = [' '.join(vocab[j] for j in np.flatnonzero(tags[row]))]
		else:
			kind = 'caption' if dataset == 'coco2017' else 'tags';
			by_id = { s['sample_id']: r for r, s in self.samples.items() }
			for t in map(json.loads, (self.base / 'texts.jsonl').open()):
				if t['sample_id'] in by_id and t['kind'] == kind:
					row = by_id[t['sample_id']];
					assert t['text_id'] in self.samples[row]['text_ids']
					self.texts.setdefault(row, []).append(t['text'])
		assert all(self.texts.get(r) and all(t.strip() for t in self.texts[r]) for r in self.rows)
		self.transforms = { True: image_transform(True), False: image_transform(False) }

	def image(self, row, train = False):
		target = (self.image_root / self.samples[int(row)]['image_path']).resolve()
		# 图片路径必须位于该数据集显式配置的根目录内。
		if not target.is_relative_to(self.image_root): raise ValueError('Image escapes approved root: ' + str(target))
		with Image.open(target) as im: return self.transforms[train](im.convert('RGB'))

	# 训练从样本已有描述中随机选一条；正式 encode_all 会分别编码全部描述后聚合。
	# labels 仅切出本折已见列用于损失，样本文本仍来自原始 caption/tags。
	def batch(self, rows, tokenize, device, train = False, rng = None):
		images = torch.stack([self.image(r, train) for r in rows]).to(device)
		texts = [self.texts[int(r)][int(rng.integers(len(self.texts[int(r)])))] if train else self.texts[int(r)][0] for r in
						 rows]
		return images, tokenize(texts, truncate = True).to(device), torch.from_numpy(
			self.labels[rows][:, self.seen].astype('float32')
			).to(device)

	def provenance(self):
		files = [
			self.splits / f'fold_{self.fold}.npz', self.splits / 'classes.json', self.splits / 'labels_task.npy',
			self.base / 'samples.jsonl'
		]
		files += ([self.base / 'tags_1k.npy', self.base / 'tag_vocabulary.json'] if self.dataset == 'nuswide' else [
			self.base / 'texts.jsonl'
		])
		return {
			'dataset': self.dataset, 'fold': self.fold, 'image_root': str(self.image_root),
			'sha256': { str(p): digest(p) for p in files }
		}
