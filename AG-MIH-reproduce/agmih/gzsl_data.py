from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .backbone import image_transform


class PairDataset(Dataset):
    """图像、全部caption的聚合文本和完整多标签按同一全局row读取。"""
    def __init__(self, rows, samples, labels, features, positions, image_root, attributes=None):
        self.rows = np.asarray(rows, dtype=np.int64)
        self.samples, self.labels = samples, labels
        self.features, self.positions = features, positions
        self.image_root, self.attributes = Path(image_root), attributes
        self.transform = image_transform()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = int(self.rows[index])
        with Image.open(self.image_root / self.samples[row]["image_path"]) as image:
            visual = self.transform(image.convert("RGB"))
        text = torch.from_numpy(np.array(self.features[self.positions[row]], dtype=np.float32))
        labels = torch.from_numpy(self.labels[row].astype(np.float32))
        attributes = torch.from_numpy(self.attributes[index]) if self.attributes is not None else torch.empty(0)
        return visual, text, labels, attributes, row
