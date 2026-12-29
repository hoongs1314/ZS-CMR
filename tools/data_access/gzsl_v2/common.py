"""v2 配置和跨平台内容签名"""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
INDEX = HERE.parent / "gzsl_splits_v2"
SPEC = json.loads((HERE / "spec.json").read_text(encoding="utf-8"))
DATASETS = SPEC["datasets"]


def require(condition, message):
    """在优化模式下也执行数据校验"""
    if not condition:
        raise ValueError(message)


def sha(path):
    """分块计算文件校验值"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def identity(value):
    """按结构内容签名 忽略排版差异"""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def signature(arrays):
    """按名称形状类型和数组内容签名 避开压缩格式差异"""
    return identity({k: [list(v.shape), v.dtype.str, hashlib.sha256(v.tobytes()).hexdigest()]
                     for k, v in arrays.items()})


def read_json(path):
    """读取 UTF-8 元数据"""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    """独占写入新文件以保护历史数据"""
    with Path(path).open("x", encoding="utf-8", newline="\n") as file:
        json.dump(value, file, indent=2, ensure_ascii=False, default=int)
        file.write("\n")


def read_npz(path):
    """只加载数值数组"""
    with np.load(path, allow_pickle=False) as source:
        return dict(source)
