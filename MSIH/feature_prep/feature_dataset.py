"""按全局行号读取特征，保持 make_gzsl_splits.py 的样本对齐关系。"""
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


def feature_paths(root, fold, subset):
    root = Path(root)
    report = json.loads((root / "report.json").read_text(encoding="utf-8"))
    if report["status"] != "complete":
        raise ValueError("特征尚未全部生成，不能用于完整实验")
    with np.load(root / "splits" / f"fold_{fold}.npz", allow_pickle=False) as f:
        rows = f[subset]
    return [root / "features" / f"{int(row):08d}.npy" for row in rows]


class MSIHFeatureDataset(Dataset):
    """返回顺序与作者 FolderDataset 相同；index 是当前子集内位置。"""
    def __init__(self, root, fold=1, subset="train"):
        self.files = feature_paths(root, fold, subset)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        data = np.load(self.files[index], allow_pickle=True).item()
        return (
            torch.from_numpy(data["image_attn"]).view(-1, 512),
            torch.from_numpy(data["text_attn"]).view(-1, 512),
            torch.from_numpy(data["image_feat"]).squeeze(0),
            torch.from_numpy(data["text_feat"]).squeeze(0),
            torch.from_numpy(data["label"]).squeeze(0),
            index,
        )
