"""PZSH 原模型的v2 固定划分 I2I 迁移编码与评价；不训练、不生成划分。"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from tools.runtime.config import folds_for
from tools.data_access.fixed_splits import fixed_split
from evaluation.feature_io import positions, sha, write_json
from evaluation.metrics.hashing import evaluate_direction_v11

DATASETS = ("nuswide", "coco2017", "mirflickr")
FIELDS = ("map_all", "p50", "map50")


def splits_for(path, dataset):
	guide = ROOT / "零样本跨模态检索固定实验指导方案.md"
	if "当前协议 v2" not in guide.read_text(encoding = "utf-8"):
		raise ValueError("实验指南已更新，请重新核对适配")
	result = [fixed_split(path, dataset, fold) for fold in folds_for(dataset)]
	eligible = result[0][1]["eligible"]
	if not all(np.array_equal(np.sort(s["eligible"]), np.sort(eligible)) for _, s in result):
		raise ValueError("各折可用样本不一致")
	return result


def set_device(device):
	if os.environ.get("CUDA_VISIBLE_DEVICES"):
		raise ValueError("禁止重映射 GPU 编号")
	import torch
	if device not in ("cpu", "cuda:1"):
		raise ValueError("只允许 CPU 或物理 GPU 1")
	if device == "cuda:1":
		torch.cuda.set_device(1)
	torch.set_num_threads(2)
	return torch


def load_codes(path, eligible):
	with np.load(path, allow_pickle = False) as z:
		rows, codes = z["rows"], z["image_codes"]
	if rows.dtype.kind not in "iu" or not np.array_equal(np.sort(rows), np.sort(eligible)):
		raise ValueError("编码样本必须与固定 eligible 完全一致")
	if codes.ndim != 2 or len(codes) != len(rows) or codes.shape[1] == 0:
		raise ValueError("编码形状错误")
	if not np.isin(codes, [-1, 1]).all():
		raise ValueError("必须提供严格 ±1 二值码，不能包含零")
	positions(rows, eligible)
	return rows, codes


def summary(folds):
	"""逐折等权；保留各折 H 后再求均值，空组不冒充零。"""
	result = { }
	for group in folds[0]:
		result[group] = { }
		for field in FIELDS:
			values = [f[group][field] for f in folds]
			result[group][field] = float(np.mean(values)) if all(v is not None for v in values) else None
	return result


def evaluate(args):
	data = splits_for(args.splits, args.dataset)
	rows, codes = load_codes(args.codes, data[0][1]["eligible"])
	metadata = json.loads(args.metadata.read_text(encoding = "utf-8"))
	if metadata["codes_sha256"] != sha(args.codes) or not metadata.get("checkpoint_sha256"):
		raise ValueError("编码来源与检查点记录缺失或不匹配")
	if metadata["dataset"] != args.dataset:
		raise ValueError("编码数据集不匹配")
	set_device(args.device)
	args.output.mkdir(parents = True, exist_ok = False)
	files = [
		args.codes, args.metadata, Path(__file__), ROOT / "evaluation/metrics/hashing.py",
		ROOT / "evaluation/evaluate_features.py", ROOT / "零样本跨模态检索固定实验指导方案.md",
		args.splits / "labels_task.npy", args.splits / "classes.json"
	]
	files += [args.splits / f"fold_{f}.npz" for f in folds_for(args.dataset)]
	hashes = { str(p): sha(p) for p in files }
	result = dict(
		method = "PZSH", task = "I2I", identity = "fixed-model v2 transfer evaluation",
		dataset = args.dataset, bits = codes.shape[1], protocol = "v2",
		device = args.device, provenance = metadata, input_sha256 = hashes,
		training_overlap = "not audited; seen/unseen refer to target test partitions",
		complete = False, folds = { }
		)
	write_json(args.output / "results.json", result)
	for fold, (labels, split) in enumerate(data, 1):
		q, g = split["query"], split["gallery"]
		metrics, arrays = evaluate_direction_v11(
			codes[positions(rows, q)], codes[positions(rows, g)], labels[q], labels[g],
			split["seen_columns"], split["unseen_columns"], device = args.device
		)
		if not all(np.isfinite(a).all() for a in arrays.values()):
			raise ValueError("评价结果存在非有限值")
		result["folds"][str(fold)] = metrics
		np.savez_compressed(
			args.output / f"fold_{fold}_per_query.npz",
			query_rows = q, gallery_rows = g, **arrays
			)
		write_json(args.output / "results.json", result)
		print(f"Completed fold {fold}: I2I", flush = True)
	if any(sha(p) != digest for p, digest in hashes.items()):
		raise ValueError("评价期间输入文件发生变化")
	result.update(complete = True, mean_folds = summary(list(result["folds"].values())))
	write_json(args.output / "results.json", result)


def encode(args):
	data = splits_for(args.splits, args.dataset)
	rows = np.sort(data[0][1]["eligible"])
	samples = { }
	needed = set(rows.tolist())
	with args.samples.open(encoding = "utf-8") as f:
		for line in f:
			item = json.loads(line)
			row = item["row_index"]
			if row in needed:
				if row in samples:
					raise ValueError(f"重复样本行号: {row}")
				samples[row] = item
	if set(samples) != needed:
		raise ValueError("基础清单缺少固定样本")
	torch = set_device(args.device)
	# 只加载本项目保存的 tensor/state_dict，模型结构继续使用作者实现。
	from model import PZSHEncoder
	from A_utils.tools_with_category_name import image_transform_for_blip
	from PIL import Image
	checkpoint = torch.load(args.checkpoint, map_location = "cpu", weights_only = True)
	config = dict(
		blip_pretrained_pth = str(args.blip_weights),
		blip_med_config = str(args.med_config), blip_vit_mode = "base"
		)
	net = PZSHEncoder(config, checkpoint["bit"])
	state = { k.removeprefix("encoder_q."): v for k, v in checkpoint["model"].items()
						if k.startswith("encoder_q.") }
	net.load_state_dict(state, strict = True)
	net.to(args.device).eval()
	transform = image_transform_for_blip()
	image_root = args.image_root.resolve()
	args.output.mkdir(parents = True, exist_ok = False)
	encoded = []
	with torch.inference_mode():
		for start in range(0, len(rows), args.batch_size):
			images = []
			for row in rows[start:start + args.batch_size]:
				path = (image_root / samples[int(row)]["image_path"]).resolve()
				if not path.is_relative_to(image_root):
					raise ValueError(f"图片路径越出指定根目录: {path}")
				with Image.open(path) as image:
					images.append(transform(image.convert("RGB")))
			_, values = net(torch.stack(images).to(args.device))
			if not torch.isfinite(values).all():
				raise ValueError("模型输出非有限值")
			# 零值固定映射到 +1，避免作者 sign() 产生第三种取值。
			encoded.append(torch.where(values >= 0, 1, -1).cpu().numpy().astype(np.int8))
	codes_path = args.output / "codes.npz"
	np.savez_compressed(codes_path, rows = rows, image_codes = np.concatenate(encoded))
	write_json(
		args.output / "metadata.json", dict(
			dataset = args.dataset, task = "I2I", upstream_commit = "3661fb194f55af48ec851aa1d9de65bf09f6a8e7",
			checkpoint_sha256 = sha(args.checkpoint), codes_sha256 = sha(codes_path),
			samples_sha256 = sha(args.samples), blip_weights_sha256 = sha(args.blip_weights),
			med_config_sha256 = sha(args.med_config), image_root = str(image_root),
			checkpoint_training = checkpoint["provenance"], zero_rule = ">=0 maps to +1",
			inference = "encoder_q only; momentum encoder is not updated",
			device = args.device
		)
		)


def main():
	parser = argparse.ArgumentParser(description = __doc__)
	commands = parser.add_subparsers(dest = "command", required = True)
	for name in ("check", "encode", "evaluate"):
		p = commands.add_parser(name)
		p.add_argument("--dataset", choices = DATASETS, required = True)
		p.add_argument("--splits", type = Path, required = True)
		if name != "check":
			p.add_argument("--output", type = Path, required = True)
			p.add_argument("--device", choices = ("cpu", "cuda:1"), default = "cuda:1")
		if name == "encode":
			for field in ("samples", "image-root", "checkpoint", "blip-weights", "med-config"):
				p.add_argument("--" + field, type = Path, required = True)
			p.add_argument("--batch-size", type = int, default = 32)
		elif name == "evaluate":
			p.add_argument("--codes", type = Path, required = True)
			p.add_argument("--metadata", type = Path, required = True)
	args = parser.parse_args()
	if args.command == "check":
		for fold, (_, s) in enumerate(splits_for(args.splits, args.dataset), 1):
			print(
				json.dumps(
					dict(
						dataset = args.dataset, fold = fold, train = len(s["train"]),
						query = len(s["query"]), gallery = len(s["gallery"])
						)
					)
				)
	else:
		globals()[args.command](args)


if __name__ == "__main__":
	main()
