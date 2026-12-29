"""固定索引图文原始数据；NUS 使用既定 1k 标签文本，COCO 保留全部 captions。"""
import sys
from pathlib import Path as _RuntimePath

sys.path.insert(
	0, str(
		next(p for p in _RuntimePath(__file__).resolve().parents if (p / '零样本跨模态检索固定实验指导方案.md').is_file())
		)
	)
from tools.runtime.config import dataset_paths
from tools.data_access.fixed_splits import validate_split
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
		paths = dataset_paths(dataset, data_root)
		self.base = paths["base"]
		self.splits = paths["splits"]
		from tools.data_access.fixed_splits import fixed_split
		from tools.data_access.fixed_splits import load_pairs
		self.labels, self.split = fixed_split(self.splits,dataset,fold)
		self.train, self.query, self.gallery, self.seen, self.unseen = validate_split(self.split, self.labels)
		self.classes = [x['name'] for x in json.loads((self.splits / 'classes.json').read_text())['columns']]
		self.rows = np.sort(self.split['eligible']);
		pairs = load_pairs(dataset,self.base,self.rows,self.splits.parent)
		self.samples = {p["row_index"]:p for p in pairs}
		self.texts = {r:p["texts"] for r,p in self.samples.items()}
		self.image_root = paths["images"]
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
