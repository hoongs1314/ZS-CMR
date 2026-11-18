"""固定划分按数组内容校验，文件封装及机器路径不参与数据身份。"""
import hashlib
import json
from pathlib import Path
import numpy as np

def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()

def validate_content(dataset, labels, classes, folds):
    registry = Path(__file__).resolve().parents[2] / "config/fixed_splits.json"
    expected = json.loads(registry.read_text(encoding="utf-8"))[dataset]
    if array_sha(labels) != expected["labels"] or classes != expected["classes"]:
        raise ValueError(f"{dataset}: 标签或类别映射与固定基准不同")
    for number, arrays in folds.items():
        actual = {key: array_sha(value) for key, value in arrays.items()}
        if actual != expected["folds"][str(number)]:
            raise ValueError(f"{dataset}: 第 {number} 折索引与固定基准不同")

def validate_directory(dataset, directory):
    directory = Path(directory)
    labels = np.load(directory / "labels_task.npy", allow_pickle=False)
    classes = json.loads((directory / "classes.json").read_text(encoding="utf-8"))
    folds = {}
    for number in (1, 2, 3):
        with np.load(directory / f"fold_{number}.npz", allow_pickle=False) as data:
            folds[number] = {key: data[key] for key in data.files}
    validate_content(dataset, labels, classes, folds)
