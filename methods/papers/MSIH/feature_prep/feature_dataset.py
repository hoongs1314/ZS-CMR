"""按全局行号读取特征，保持 make_gzsl_splits.py 的样本对齐关系。"""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def feature_paths(root, fold, subset):
	root = Path(root)
	report = json.loads((root / "report.json").read_text(encoding = "utf-8"))
	if report["status"] != "complete":
		raise ValueError("特征尚未全部生成，不能用于完整实验")
	from tools.runtime.config import split_dir
	from tools.data_access.fixed_splits import fixed_split
	ds = json.loads((root/"metadata.json").read_text(encoding="utf-8"))["dataset"]
	ds = "coco2017" if ds=="coco" else ds
	rows = fixed_split(split_dir(ds),ds,fold)[1][subset]
	return [root / "features" / f"{int(row):08d}.npy" for row in rows]


class MSIHFeatureDataset(Dataset):
	"""返回顺序与作者 FolderDataset 相同；index 是当前子集内位置。"""

	def __init__(self, root, fold = 1, subset = "train"):
		self.files = feature_paths(root, fold, subset)
		from tools.data_access.fixed_splits import cache_columns
		meta = json.loads((Path(root)/"metadata.json").read_text(encoding="utf8"))
		ds = "coco2017" if meta["dataset"]=="coco" else meta["dataset"]
		self.columns = cache_columns(ds,json.loads((Path(root)/"splits/classes.json").read_text(encoding="utf8")))

	def __len__(self):
		return len(self.files)

	def __getitem__(self, index):
		data = np.load(self.files[index], allow_pickle = True).item()
		return (
			torch.from_numpy(data["image_attn"]).view(-1, 512),
			torch.from_numpy(data["text_attn"]).view(-1, 512),
			torch.from_numpy(data["image_feat"]).squeeze(0),
			torch.from_numpy(data["text_feat"]).squeeze(0),
			torch.from_numpy(data["label"].reshape(-1)[self.columns]),
			index,
		)
