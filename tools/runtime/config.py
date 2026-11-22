"""共享配置只读环境变量；不安装依赖、不创建目录。"""
import os
from pathlib import Path

DATASETS = ("nuswide", "coco2017", "mirflickr")
REPOSITORY = Path(__file__).resolve().parents[2]


def path(name, default):
	return Path(os.path.expandvars(os.environ.get("ZS_CMR_" + name, str(default)))).expanduser().resolve()


def settings():
	root = path("ROOT", REPOSITORY)
	data = path("DATA_ROOT", Path.home() / "datasets")
	weights = path("WEIGHTS_ROOT", data / "weights")
	return dict(
		root = root, data = data, processed = data / "processed", features = data / "features",
		weights = weights, output = path("OUTPUT_ROOT", root / "runs"),
		clip = path("CLIP_B16", weights / "ViT-B-16.pt"),
		attributes = path("ATTRIBUTES_ROOT", data / "attributes"),
		split_source = path("SPLIT_SOURCE", data / "fixed_splits"),
		checks = path("CHECKS_ROOT", data / "checks"),
		device = os.environ.get("ZS_CMR_DEVICE", "cuda:0"),
		seed = int(os.environ.get("ZS_CMR_SEED", "2024")),
		threads = int(os.environ.get("ZS_CMR_THREADS", "2"))
		)


def dataset_paths(dataset, data_root=None):
	if dataset not in DATASETS:
		raise ValueError("未知数据集: " + dataset)
	c = settings()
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
		splits = c["processed"] / (dataset + "_splits"),
		heads = c["features"] / (dataset + "_clip_heads"),
		global_features = c["processed"] / (dataset + "_clip_global"),
		semantics = c["processed"] / (dataset + "_class_semantics"),
		tzshml = c["features"] / (dataset + "_tzshml"),
		attributes = c["attributes"] / (dataset + ".npz")
		)
