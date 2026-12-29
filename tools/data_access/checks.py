"""内层验证与外层按选定协议绑定同一折"""
from pathlib import Path
from .gzsl_v2.common import signature, require
from .fixed_splits import fixed_split
from tools.runtime.config import split_dir, folds_for, PROTOCOL, settings


def validate_checks(dataset, fold, labels, split, path=None):
    """核对传入数据并仅返回本折冻结的模拟划分"""
    folder = split_dir(dataset)
    if path is not None:
        require(Path(path).resolve() == (settings()["checks"] / dataset / f"fold_{fold}.npz").resolve(), "检查名单与所选协议不一致")
    y, official = fixed_split(folder,dataset,fold)
    require(signature({"labels":labels}) == signature({"labels":y}) and signature(split)==signature(official),
            "训练与内层验证必须使用同一折")
    return {k:v for k,v in official.items() if k.startswith("inner_") or k in ("heldout_columns", "check")}


def prepare_checks(dataset):
    """只读核对各折内层输入"""
    rows = []
    for f in folds_for(dataset):
        _, s = fixed_split(split_dir(dataset),dataset,f)
        rows.append(dict(fold=f, **{k:len(s[k]) for k in ("inner_train","inner_query","inner_gallery")}))
    return dict(dataset=dataset,version=PROTOCOL,status="complete",folds=rows)
