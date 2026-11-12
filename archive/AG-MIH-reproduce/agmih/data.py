from pathlib import Path

import numpy as np
import torch


def generate_simulation(cfg, seed):
    """人为定义的属性组合世界；所有标签均来自生成规则，并非真实数据标注。"""
    rng = np.random.default_rng(seed)
    seen, unseen, attributes = cfg["seen_classes"], cfg["unseen_classes"], cfg["attributes"]
    classes = seen + unseen
    prototypes = []
    while len(prototypes) < classes:
        row = np.zeros(attributes, dtype=np.float32)
        row[rng.choice(attributes, cfg["active_attributes"], replace=False)] = 1
        if not any(np.array_equal(row, old) for old in prototypes):
            prototypes.append(row)
    prototypes = np.stack(prototypes)
    # 两个独立投影共享属性因子；投影按生成分布预先固定，训练不接触未见类别样本。
    visual_basis = rng.normal(size=(attributes, cfg["visual_dim"])).astype(np.float32)
    visual_basis /= np.linalg.norm(visual_basis, axis=1, keepdims=True)
    text_basis = rng.normal(size=(attributes, cfg["text_dim"])).astype(np.float32)
    text = prototypes @ text_basis / np.sqrt(cfg["active_attributes"])
    text += rng.normal(0, cfg["noise"], text.shape)

    def images(class_ids, per_class, prefix):
        regions, channels = cfg["instances"], cfg["visual_dim"]
        xs, ys, ids = [], [], []
        for label in class_ids:
            present = np.flatnonzero(prototypes[label])
            for index in range(per_class):
                local = np.zeros((regions, attributes), dtype=np.float32)
                # 多数区域包含一个类属性；少量背景区域独立采样噪声。
                for m in range(regions):
                    if rng.random() >= cfg["background_fraction"]:
                        local[m, rng.choice(present)] = 1
                instance = local @ visual_basis
                instance += rng.normal(0, cfg["noise"] / np.sqrt(channels), instance.shape)
                xs.append(instance)
                ys.append(label)
                ids.append(f"{prefix}-{label}-{index}")
        order = rng.permutation(len(ys))
        return np.stack(xs)[order].astype(np.float32), np.array(ys, dtype=np.int64)[order], np.array(ids)[order]

    train_x, train_y, train_ids = images(range(seen), cfg["train_per_class"], "train")
    gallery_x, gallery_y, gallery_ids = images(range(seen, classes), cfg["gallery_per_class"], "gallery")
    return {"train_instances": train_x, "train_labels": train_y, "train_ids": train_ids,
            "gallery_instances": gallery_x, "gallery_labels": gallery_y, "gallery_ids": gallery_ids,
            "class_text": text.astype(np.float32), "class_attributes": prototypes,
            "seen_ids": np.arange(seen, dtype=np.int64),
            "unseen_ids": np.arange(seen, classes, dtype=np.int64),
            "data_kind": np.array("synthetic_attribute_composition"), "data_seed": np.array(seed)}


def validate_data(data, cfg):
    if ("train_images" in data) == ("train_instances" in data):
        raise ValueError("请选择一种视觉输入：原图路径或区域特征")
    seen, unseen = data["seen_ids"], data["unseen_ids"]
    if set(seen) & set(unseen) or len(seen) != cfg["seen_classes"] or len(unseen) != cfg["unseen_classes"]:
        raise ValueError("已见与未见类别划分无效")
    all_ids = np.concatenate([seen, unseen])
    if len(np.unique(all_ids)) != len(all_ids) or not np.array_equal(np.sort(all_ids), np.arange(len(all_ids))):
        raise ValueError("类别 ID 必须连续，并由 seen_ids/unseen_ids 完整划分")
    if data["class_text"].shape != (len(all_ids), cfg["text_dim"]) or data["class_attributes"].shape != (len(all_ids), cfg["attributes"]):
        raise ValueError("类别文本或属性尺寸与配置不符")
    if not np.isin(data["class_attributes"], [0, 1]).all():
        raise ValueError("当前论文路径要求二值类别属性")
    for split, allowed in [("train", seen), ("gallery", unseen)]:
        images_mode = "train_images" in data
        x = data[f"{split}_images"] if images_mode else data[f"{split}_instances"]
        y, ids = data[f"{split}_labels"], data[f"{split}_ids"]
        if not images_mode and (x.ndim != 3 or x.shape[1:] != (cfg["instances"], cfg["visual_dim"])):
            raise ValueError(f"{split} 区域特征形状不匹配")
        if len(x) != len(y) or len(y) != len(ids) or len(set(ids.tolist())) != len(ids):
            raise ValueError(f"{split} 样本对应关系无效")
        if not np.issubdtype(y.dtype, np.integer) or not set(y.tolist()).issubset(set(allowed.tolist())):
            raise ValueError(f"{split} 类别越界或泄漏")
        if set(y.tolist()) != set(allowed.tolist()):
            raise ValueError(f"{split} 有类别缺少样本")
    if set(data["train_ids"].tolist()) & set(data["gallery_ids"].tolist()):
        raise ValueError("训练与检索样本 ID 重复")
    keys = ["class_text", "class_attributes"]
    if "train_instances" in data:
        keys += ["train_instances", "gallery_instances"]
    for key in keys:
        if not np.isfinite(data[key]).all():
            raise ValueError(f"{key} 含非有限数值")


def load_data(path, cfg):
    with np.load(Path(path), allow_pickle=False) as archive:
        data = dict(archive)
    validate_data(data, cfg)
    return data


class VisualDataset(torch.utils.data.Dataset):
    def __init__(self, data, split, root):
        self.labels = data[f"{split}_labels"]
        self.images_mode = "train_images" in data
        self.values = data[f"{split}_images"] if self.images_mode else data[f"{split}_instances"]
        self.root = Path(root)
        if self.images_mode:
            from .backbone import image_transform
            self.transform = image_transform()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        if self.images_mode:
            from PIL import Image
            with Image.open(self.root / str(self.values[index])) as image:
                value = self.transform(image.convert("RGB"))
        else:
            value = torch.as_tensor(self.values[index], dtype=torch.float32)
        return value, int(self.labels[index])
