"""统一单次实验：plan/check 不训练；train 明确执行本项目适配代码。"""
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from .config import DATASETS, dataset_paths, settings
from .registry import METHODS


def parser(method):
	c = settings()
	p = argparse.ArgumentParser(description = method + "：本项目统一实验入口")
	p.add_argument("--mode", choices = ("plan", "check", "train"), default = "plan")
	p.add_argument("--dataset", choices = DATASETS, default = os.environ.get("ZS_CMR_DATASET", "mirflickr"))
	p.add_argument("--fold", type = int, choices = (1, 2, 3), default = int(os.environ.get("ZS_CMR_FOLD", "1")))
	p.add_argument("--seed", type = int, default = c["seed"])
	p.add_argument("--device", default = c["device"])
	p.add_argument("--output", type = lambda x: Path(x).expanduser().resolve())
	p.add_argument("--bits", type = int, choices = (8, 16, 32, 64, 128))
	p.add_argument("--epochs", type = int)
	p.add_argument("--batch-size", type = int)
	p.add_argument("--active-bits", type = int, help = "仅 TZSHML 使用作者结构参数，不等同最终码长")
	if method == "MDVAE":
		p.add_argument(
			"--features", type = lambda x: Path(x).expanduser().resolve(),
			help = "MDVAE 独立特征目录；默认复用 CLIP B/16"
			)
	return p


def make_plan(method, a):
	c = settings();
	d = dataset_paths(a.dataset);
	spec = METHODS[method]
	folder = c["root"] / spec["folder"]
	stamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S_%f")
	out = a.output or c["output"] / method / (a.dataset + "_f" + str(a.fold) + "_s" + str(a.seed) + "_" + stamp)
	result = dict(
		method = method, dataset = a.dataset, fold = a.fold, seed = a.seed, device = a.device,
		output = str(out), guide = "1.1.3", commands = [], required = [], blocked = spec.get("blocked")
		)
	if result["blocked"]:
		return result
	if a.seed < 0 or (a.active_bits is not None and a.active_bits < 1):
		raise ValueError("seed 不得为负，active-bits 必须为正")
	if a.epochs is not None and a.epochs <= 0 or a.batch_size is not None and a.batch_size < 2:
		raise ValueError("epochs 必须为正数，batch-size 至少为 2")
	if spec["kind"] == "continuous" and a.bits is not None:
		raise ValueError("连续阶段不接收 --bits；阶段2复用阶段1产物单独执行后置哈希")
	if method == "TZSHML" and (a.bits is not None or a.epochs is not None):
		raise ValueError("TZSHML 使用 --active-bits；迭代机制沿用作者实现，不使用 --bits/--epochs")
	if method != "TZSHML" and a.active_bits is not None:
		raise ValueError("--active-bits 仅适用于 TZSHML")
	if method in ("DePro", "PuXIM") and (a.epochs is not None or a.batch_size is not None):
		raise ValueError("DePro/PuXIM 保留固定作者适配轮数及采样批量，暂不开放覆盖")
	if method == "ZSDH_ACC" and a.batch_size is not None:
		raise ValueError("ZSDH_ACC 全矩阵求解不使用 --batch-size")
	if method in ("TZSHML", "ZSDH_ACC") and a.device != "cpu":
		raise ValueError(method + " 的求解器使用 CPU，请指定 --device cpu")
	if method in ("MSIH", "DePro", "PuXIM") and not a.device.startswith("cuda:"):
		raise ValueError(method + " 的当前训练实现需要 CUDA 设备")
	required = [d["splits"] / n for n in ("classes.json", "labels_task.npy", "fold_1.npz", "fold_2.npz", "fold_3.npz")]
	py = [sys.executable, "-B", "-u"]
	evaluator = [os.environ.get("ZS_CMR_EVAL_PYTHON", sys.executable), "-B", "-u"]
	trainout = out / "training"

	def cmd(script, *args):
		return py + [str(c["root"] / script)] + list(map(str, args))

	def evaluate(source, name):
		return evaluator + [
			"-m", "evaluation.evaluate_features", "--source", str(source),
			"--splits", str(d["splits"]), "--dataset", a.dataset, "--fold", str(a.fold),
			"--method", name, "--device", a.device, "--seed", str(a.seed),
			"--output", str(out / "evaluation")
		]

	if method == "MSIH":
		required += [d["heads"] / "metadata.json", d["heads"] / "report.json", d["heads"] / "features"]
		commands = [
			cmd(
				spec["folder"] + "/main_gzsl.py", "--mode", "train", "--features", d["heads"],
				"--splits", d["splits"], "--output", trainout, "--fold", a.fold, "--bits", a.bits or 32,
				"--seed", a.seed, "--device", a.device, "--epochs", a.epochs or (100 if a.dataset == "coco2017" else 10),
				"--batch-size", a.batch_size or 128
				)
		]
	elif method == "JFSE":
		required += [d["global_features"] / n for n in
								 ("image.npy", "text.npy", "labels.npy", "row_indices.npy", "report.json", f"fold_{a.fold}.npz")]
		required += [d["semantics"] / "class_semantics.npy"]
		commands = [
			cmd(
				spec["folder"] + "/run_gzsl.py", "--mode", "train", "--data", d["global_features"],
				"--semantics", d["semantics"], "--output", trainout, "--fold", a.fold,
				"--seed", a.seed, "--device", a.device.replace("cuda:", "gpu:"),
				"--epochs", a.epochs or 500, "--batch-size", a.batch_size or 64
				),
			evaluate(trainout / "embeddings.npz", method)
		]
	elif method == "MDVAE":
		feature_dir = getattr(a, "features", None) or d["global_features"]
		result["features"] = str(feature_dir)
		required += [feature_dir / n for n in ("image.npy", "text.npy", "labels.npy", "row_indices.npy", "report.json")]
		commands = [
			cmd(
				spec["folder"] + "/train_gzsl.py", "--dataset", a.dataset, "--fold", a.fold,
				"--epochs", a.epochs or 50, "--device", a.device, "--seed", a.seed,
				"--batch-size", a.batch_size or 64, "--output", trainout
				), evaluate(trainout / "embeddings.npz", method)
		]
		if getattr(a, "features", None) is not None:
			commands[0] += ["--features", str(feature_dir)]
	elif method in ("DePro", "PuXIM"):
		required += [c["clip"], d["images"], d["base"] / "samples.jsonl", d["base"] / "texts.jsonl"]
		if a.dataset == "nuswide":
			required += [d["base"] / "tags_1k.npy", d["base"] / "tag_vocabulary.json"]
		commands = [
			py + [
				"-m", "tools.experiments.depro_puxim.run", "--method", method, "--dataset", a.dataset,
				"--fold", str(a.fold), "--seed", str(a.seed), "--weights", str(c["clip"]), "--device", a.device, "--output",
				str(trainout)
			]
		]
	elif method == "TZSHML":
		required += [d["attributes"]] + [d["tzshml"] / n for n in
																		 ("image.npy", "text.npy", "row_index.npy", "manifest.json")]
		commands = [
			cmd(
				spec["folder"] + "/run_fixed_fold.py", "--splits", d["splits"], "--features", d["tzshml"],
				"--attributes", d["attributes"], "--fold", a.fold, "--seed", a.seed, "--output", trainout,
				"--active-bits", a.active_bits or 2, "--batch-size", a.batch_size or 1024
				)
		]
	else:
		required += [d["global_features"] / "dataset.mat", d["semantics"] / "class_semantics.mat"]

		def mq(v):
			return "'" + str(v).replace("'", "''") + "'"

		call = "addpath(" + mq(folder) + "); run_gzsl(" + ",".join(
			[
				mq(d["global_features"] / "dataset.mat"), mq(d["semantics"] / "class_semantics.mat"),
				str(a.fold), str(a.bits or 32), "'train'", mq(trainout / "codes.mat"), str(a.epochs or 10), str(a.seed)
			]
		) + ");"
		commands = [[os.environ.get("ZS_CMR_OCTAVE", "octave"), "--quiet", "--eval", call]]
	if method in ("TZSHML", "ZSDH_ACC"):
		commands.append(
			evaluator + [
				"-m", "tools.runtime.evaluate_hash", "--source",
				str(trainout / ("codes.mat" if method == "ZSDH_ACC" else "codes.npz")),
				"--splits", str(d["splits"]), "--dataset", a.dataset, "--fold", str(a.fold),
				"--method", method, "--seed", str(a.seed), "--device", a.device, "--output", str(out / "evaluation")
			]
			)
	result.update(commands = commands, required = list(map(str, required)), kind = spec["kind"])
	return result


def check(plan):
	if plan["blocked"]:
		return [plan["blocked"]]
	return ["缺少资源: " + p for p in plan["required"] if not Path(p).exists()]


def main(method, argv = None):
	p = parser(method);
	a = p.parse_args(argv)
	try:
		plan = make_plan(method, a)
	except ValueError as e:
		p.error(str(e))
	problems = check(plan)
	plan["resource_errors"] = problems
	if a.mode in ("plan", "check"):
		plan["status"] = "blocked" if problems else "resources_present"
		print(json.dumps(plan, ensure_ascii = False, indent = 2))
		if a.mode == "check" and problems: raise SystemExit(2)
		return
	if problems: p.error("\n".join(problems))
	c = settings()
	# check 只查资源；实际训练前用已有实现检查固定三折语义。
	from tools.data_access.cli import validate_splits
	splits = dataset_paths(a.dataset)["splits"]
	validate_splits(splits, a.dataset)
	out = Path(plan["output"]);
	out.mkdir(parents = True, exist_ok = False)
	if method == "ZSDH_ACC": (out / "training").mkdir()
	env = os.environ.copy()
	env["PYTHONPATH"] = str(c["root"]) + os.pathsep + env.get("PYTHONPATH", "")
	for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
		env[key] = str(c["threads"])
	plan["guide_sha256"] = hashlib.sha256((c["root"] / "零样本跨模态检索固定实验指导方案.md").read_bytes()).hexdigest()
	plan["status"] = "running"
	record = out / "launch.json"

	def save():
		record.write_text(json.dumps(plan, ensure_ascii = False, indent = 2), encoding = "utf-8")

	save()
	try:
		for i, command in enumerate(plan["commands"]):
			with (out / (f"step_{i + 1}.log")).open("w", encoding = "utf-8") as log:
				subprocess.run(command, cwd = c["root"], env = env, stdout = log, stderr = subprocess.STDOUT, check = True)
		plan["status"] = "commands_completed"
		plan["evaluation"] = "see_adapter_results"
	except BaseException:
		plan["status"] = "failed";
		save();
		raise
	save()
	print(str(record))
