"""现有 MSIH 特征和全局行号划分的读取、核验。"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from tools.data_access.fixed_splits import fixed_split, cache_columns
from tools.runtime.config import MANIFEST_ID, PROTOCOL
from torch.utils.data import Dataset


def require(condition, message):
	if not condition:
		raise ValueError(message)


def digest(path):
	return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class FeatureDataset(Dataset):
	def __init__(self, root, rows, labels):
		self.root = Path(root)
		self.rows = np.asarray(rows, dtype = np.int64)
		self.labels = labels
		# 旧冻结缓存只复用张量 按类名映射监督
		meta = json.loads((self.root / "metadata.json").read_text(encoding="utf-8"))
		classes = json.loads((self.root / "splits/classes.json").read_text(encoding="utf-8"))
		self.width = len(classes["columns"])
		self.columns = cache_columns("coco2017" if meta["dataset"]=="coco" else meta["dataset"], classes)
		self.files = [self.root / "features" / f"{int(row):08d}.npy" for row in self.rows]

	def __len__(self):
		return len(self.rows)

	def __getitem__(self, index):
		row = int(self.rows[index])
		item = np.load(self.files[index], allow_pickle = True).item()
		require(int(item["row_index"]) == row, f"row_index mismatch: {self.files[index]}")
		tensors = []
		for key, shape in (
				("image_attn", (1, 144, 512)), ("text_attn", (1, 96, 512)),
				("image_feat", (1, 512)), ("text_feat", (1, 512))
		):
			value = item[key]
			require(
				value.shape == shape and value.dtype == np.float32,
				f"{self.files[index]}: invalid {key} shape/dtype"
				)
			require(np.isfinite(value).all(), f"{self.files[index]}: nonfinite {key}")
			tensors.append(torch.from_numpy(value).squeeze(0))
		label = np.asarray(item["label"]).reshape(-1)
		label = label.reshape(self.width)[self.columns]
		require(np.array_equal(label, self.labels[row]), f"{self.files[index]}: label mismatch")
		return (*tensors, torch.from_numpy(label.astype(np.float32)), index)


def load_bundle(features, splits, fold):
	root, split_root = Path(features).resolve(), Path(splits).resolve()
	report = json.loads((root / "report.json").read_text())
	require(
		report.get("status") == "complete",
		f"Feature extraction is not complete: {root / 'report.json'}"
		)
	meta = json.loads((root / "metadata.json").read_text())
	dataset = "coco2017" if meta["dataset"]=="coco" else meta["dataset"]
	labels, split = fixed_split(split_root, dataset, fold)
	eligible = split["eligible"]
	# 缓存只校验其自身来源 不读取缓存中的历史折号
	require(digest(root / "splits/classes.json") == meta["split_sha256"]["classes.json"], "特征类别签名不符")
	cache_columns(dataset, json.loads((root / "splits/classes.json").read_text(encoding="utf-8")))
	# 文件名对应原始全局行号；不以目录排序后的位置作为样本编号。
	available = { }
	for path in (root / "features").iterdir():
		if path.suffix == ".npy":
			require(not path.is_symlink(), f"Feature symlink is unsupported: {path}")
			available[path.name] = path.stat().st_size
	missing = [int(row) for row in eligible if available.get(f"{int(row):08d}.npy", 0) <= 0]
	require(not missing, f"Missing/empty features: {missing[:10]} (total {len(missing)})")
	require(len(eligible) <= meta["eligible_count"], "Eligible count mismatch")
	fingerprint = {
		"protocol": PROTOCOL, "manifest_id": MANIFEST_ID,
		"metadata": digest(root / "metadata.json"),
		"fold": digest(split_root / f"fold_{fold}.npz"),
		"labels": digest(split_root / "labels_task.npy")
	}
	return root, labels, split, meta, fingerprint


def check_features(root, labels, split, full = False):
	rows = np.sort(split["eligible"])
	if not full:
		rows = np.unique(
			np.concatenate(
				[
					values[np.linspace(0, len(values) - 1, min(32, len(values)), dtype = int)]
					for values in (split["train"], split["query"], split["gallery"])
				]
			)
		)
	dataset = FeatureDataset(root, rows, labels)
	for index in range(len(dataset)):
		dataset[index]
		if full and (index + 1) % 10000 == 0:
			print(f"Checked {index + 1}/{len(dataset)} features", flush = True)
	return {
		"eligible": len(split["eligible"]), "train": len(split["train"]),
		"query": len(split["query"]), "gallery": len(split["gallery"]),
		"decoded_feature_files": len(dataset), "full_feature_check": full
	}


class FrozenHeadSource:
	"""按正式行号分批提取冻结 CLIP 各头特征"""

	def __init__(self, folder, fold, device):
		"""核对全量图文和权重后建立只读特征源"""
		from tools.runtime.config import dataset_paths, settings
		from tools.data_access.fixed_splits import load_pairs
		from methods.papers.MSIH.feature_prep import extract_msih_features as ext
		folder = Path(folder)
		ds = folder.name
		d = dataset_paths(ds)
		weight = settings()["clip"]
		require(digest(weight) == ext.WEIGHT_SHA, "CLIP 权重签名不符")
		self.labels, self.split = fixed_split(folder, ds, fold)
		pairs = load_pairs(ds, d["base"], self.split["eligible"], folder.parent)
		self.samples = {r["row_index"]:r for r in pairs}
		self.images = d["images"]
		self.ext, self.device = ext, torch.device(device)
		self.encoder = None
		self.tokenizer = ext.SimpleTokenizer()
		self.weight = weight
		self.fingerprint = dict(protocol=PROTOCOL, manifest_id=MANIFEST_ID, source="frozen_clip_stream",
			dataset=ds, weights=ext.WEIGHT_SHA, extractor=digest(ext.__file__),
			fold=digest(folder/f"fold_{fold}.npz"), labels=digest(folder/"labels_task.npy"),
			samples=digest(d["base"]/"samples.jsonl"), texts=digest(d["base"]/"texts.jsonl"))

	def batches(self, rows, size=48):
		"""按指定次序提取图文特征并逐图平均多条描述"""
		if self.encoder is None:
			self.encoder = self.ext.HeadExtractor(self.ext.load_encoder(self.weight, self.device))
		for start in range(0,len(rows),size):
			ids = rows[start:start+size]
			group = [self.samples[int(r)] for r in ids]
			images = torch.stack([self.ext.preprocess_image(self.images/r["image_path"]) for r in group])
			ih, ig = self.encoder.images(images.to(self.device))
			lengths = [len(r["texts"]) for r in group]
			flat = [t for r in group for t in r["texts"]]
			parts = []
			for i in range(0,len(flat),size):
				tokens, _ = self.ext.tokenize(flat[i:i+size], self.tokenizer)
				parts.append(tuple(x.cpu() for x in self.encoder.texts(tokens.to(self.device))))
			th,tg = [torch.stack([a.mean(0) for a in torch.cat(values).split(lengths)]) for values in zip(*parts)]
			features = (ih.cpu(), th, ig.cpu(), tg)
			require(all(torch.isfinite(t).all().item() for t in features), "CLIP 输出包含非有限数值")
			yield (*features, torch.from_numpy(self.labels[ids].astype(np.float32)), torch.arange(start,start+len(ids)))

	def training_data(self, rows):
		"""仅把当折纯已见训练特征保留在内存供选头和训练复用"""
		n = len(rows)
		shapes = [(144,512),(96,512),(512,),(512,)]
		# 训练集按行分配一次 避免拼接峰值及整库落盘
		tensors = [torch.empty((n,*shape),dtype=torch.float32) for shape in shapes]
		for batch in self.batches(rows):
			offset = int(batch[-1][0])
			for dst, x in zip(tensors,batch[:4]):
				dst[offset:offset+len(x)].copy_(x)
		return torch.utils.data.TensorDataset(*tensors,torch.from_numpy(self.labels[rows].astype(np.float32)),torch.arange(n))
