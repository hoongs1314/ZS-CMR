"""共享配置只读环境变量；不安装依赖、不创建目录。"""
import os
from pathlib import Path

from tools.data_access.gzsl_v2.common import DATASETS as SPECS, INDEX, HERE, read_json, identity

DATASETS = tuple(SPECS)
REPOSITORY = Path(__file__).resolve().parents[2]
# 只向本次启动的子进程传递协议 不修改用户终端与服务器配置
PROTOCOL = os.environ.get("ZS_CMR_PROTOCOL", "v1")
V1_INDEX = INDEX.parent / "gzsl_splits_v1"
V1_CHECKS = REPOSITORY / "config/checks"


def manifest_id(protocol):
	"""分别标识默认三折和保留的 v2 发行包"""
	if protocol == "v1":
		signature = identity([read_json(REPOSITORY / "config/fixed_splits.json"), read_json(V1_CHECKS / "manifest.json")])
		if signature != "100bc8c936ce94a7357aad2f65fc52e8e1ed633657687543463220f86db1db8b":
			raise ValueError("v1 历史索引或检查集基准已变化")
		return signature
	if protocol == "v2":
		return read_json(HERE / "release.json")["manifest_id"]
	raise ValueError(f"未知实验协议 {protocol}")


MANIFEST_ID = manifest_id(PROTOCOL)


def folds_for(dataset, selected=None, *, protocol=PROTOCOL):
	"""按正式类别组返回该数据集允许的折号"""
	if dataset not in DATASETS or protocol not in ("v1", "v2"):
		raise ValueError(f"未知协议或数据集 {protocol}/{dataset}")
	valid = (1, 2, 3) if protocol == "v1" else tuple(range(1, len(SPECS[dataset]["groups"]) + 1))
	if selected is None:
		return valid
	if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(valid):
		raise ValueError(f"{dataset} {protocol} 折号必须取自 {valid} 且无重复")
	return tuple(selected)


def index_root(protocol):
	"""按协议定位独立的固定索引"""
	if protocol == "v1":
		return path("V1_INDEX", V1_INDEX)
	if protocol == "v2":
		return path("V2_INDEX", INDEX)
	raise ValueError(f"未知实验协议 {protocol}")


def split_dir(dataset, protocol=PROTOCOL):
	"""选择本次实验的固定数据集目录"""
	folds_for(dataset, protocol=protocol)
	return index_root(protocol) / dataset


def path(name, default):
	return Path(os.path.expandvars(os.environ.get("ZS_CMR_" + name, str(default)))).expanduser().resolve()


def settings(protocol=PROTOCOL):
	root = path("ROOT", REPOSITORY)
	data = path("DATA_ROOT", Path.home() / "datasets")
	weights = path("WEIGHTS_ROOT", data / "weights")
	return dict(
		root = root, data = data, processed = data / "processed", features = data / "features",
		weights = weights, output = path("OUTPUT_ROOT", root / "runs") / protocol,
		clip = path("CLIP_B16", weights / "ViT-B-16.pt"),
		attributes = path("ATTRIBUTES_ROOT", data / "attributes"),
		split_source = index_root(protocol),
		checks = V1_CHECKS if protocol == "v1" else index_root(protocol),
		device = os.environ.get("ZS_CMR_DEVICE", "cuda:0"),
		seed = 2026,
		threads = int(os.environ.get("ZS_CMR_THREADS", "2"))
		)


def dataset_paths(dataset, data_root=None, *, protocol=PROTOCOL):
	if dataset not in DATASETS:
		raise ValueError("未知数据集: " + dataset)
	c = settings(protocol)
	suffix = "" if protocol == "v1" else "_v2"
	if data_root is not None:
		c["data"] = Path(data_root).expanduser().resolve()
		c["processed"] = c["data"] / "processed"
		c["features"] = c["data"] / "features"
	raw = path("RAW_" + dataset.upper(), c["data"] / "raw" / dataset)
	images = path(
		"IMAGES_" + dataset.upper(), raw / { "nuswide": "Flickr", "mirflickr": "mirflickr", "coco2017": "" }[dataset]
		)
	return dict(
		raw = raw, images = images, base = c["processed"] / (dataset + "_base"),
		splits = split_dir(dataset, protocol),
		heads = c["features"] / (dataset + "_clip_heads"),
		global_features = c["processed"] / (dataset + "_clip_global" + suffix),
		semantics = c["processed"] / (dataset + "_class_semantics" + suffix),
		tzshml = c["features"] / (dataset + "_tzshml" + suffix),
		attributes = c["attributes"] / (dataset + ".npz")
		)
