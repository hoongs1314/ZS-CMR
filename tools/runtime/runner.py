"""统一单次实验：plan/check 不训练；train 明确执行本项目适配代码。"""
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from .config import DATASETS, dataset_paths, settings, folds_for, PROTOCOL, manifest_id
from types import SimpleNamespace
from .registry import METHODS, adapter


def parser(method):
	c = settings()
	p = argparse.ArgumentParser(description = method + "：本项目统一实验入口")
	p.add_argument("--protocol", choices=("v1", "v2"), default=PROTOCOL, help="默认 v1 固定三折，v2 仅供规划")
	p.add_argument("--mode", choices = ("plan", "check", "train"), default = "plan")
	p.add_argument("--dataset", choices = DATASETS, default = os.environ.get("ZS_CMR_DATASET", "mirflickr"))
	p.add_argument("--fold", type = int, default = int(os.environ.get("ZS_CMR_FOLD", "1")))
	p.add_argument("--seed", type = int, default = c["seed"])
	p.add_argument("--device", default = c["device"])
	p.add_argument("--output", type = lambda x: Path(x).expanduser().resolve())
	p.set_defaults(bits=None, epochs=None, batch_size=None, active_bits=None)
	if not METHODS[method].get("blocked"):
		add_arguments = getattr(adapter(method), "add_arguments", None)
		if add_arguments:
			add_arguments(p)
	else:
		p.add_argument("--bits", type = int, choices = (16, 32, 64, 128))
		p.add_argument("--epochs", type = int)
		p.add_argument("--batch-size", type = int)
		p.add_argument("--active-bits", type = int, help = "仅 TZSHML 使用作者结构参数，不等同最终码长")
	return p


def make_plan(method, a):
	protocol = getattr(a, "protocol", PROTOCOL)
	c = settings(protocol)
	d = dataset_paths(a.dataset, protocol=protocol)
	folds = folds_for(a.dataset, protocol=protocol)
	folds_for(a.dataset, [a.fold], protocol=protocol)
	spec = METHODS[method]
	folder = c["root"] / spec["folder"]
	stamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S_%f")
	out = a.output or c["output"] / method / (a.dataset + "_f" + str(a.fold) + "_s" + str(a.seed) + "_" + stamp)
	# 显式自定义目录也必须隔离 v1，防止旧版续跑写入 v2 归档
	if a.output and (("v2" if protocol == "v1" else "v1") in out.parts):
		raise ValueError("输出目录与协议冲突")
	if a.output and protocol == "v1" and "v1" not in out.parts:
		raise ValueError("v1 自定义输出目录须包含独立 v1 路径段")
	result = dict(
		protocol=protocol, manifest_id=manifest_id(protocol), method = method, dataset = a.dataset, fold = a.fold, seed = a.seed, device = a.device,
		output = str(out), guide_sha256 = hashlib.sha256((c["root"] / "零样本跨模态检索固定实验指导方案.md").read_bytes()).hexdigest(), commands = [], required = [], blocked = spec.get("blocked")
		)
	if result["blocked"]:
		return result
	if a.seed != 2026 or (a.active_bits is not None and a.active_bits < 1):
		raise ValueError("训练种子须为 2026，active-bits 必须为正")
	if a.epochs is not None and a.epochs <= 0 or a.batch_size is not None and a.batch_size < 2:
		raise ValueError("epochs 必须为正数，batch-size 至少为 2")
	required = [d["splits"] / n for n in ("classes.json", "labels_task.npy", *(f"fold_{f}.npz" for f in folds))]
	result["environment"] = {"ZS_CMR_PROTOCOL": protocol}
	if protocol == "v1":
		addendum = c["root"] / "docs/configuration/protocol_v1.md"
		result["protocol_guide_sha256"] = hashlib.sha256(addendum.read_bytes()).hexdigest()
		required.extend(c["checks"] / a.dataset / f"fold_{f}.npz" for f in folds)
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

	context = SimpleNamespace(
		method=method, c=c, d=d, folder=folder, out=out, spec=spec, trainout=trainout,
		py=py, evaluator=evaluator, cmd=cmd, evaluate=evaluate, required=required, result=result,
	)
	commands = adapter(method).make_plan(a, context)
	result["supplementary"] = "required" if spec["kind"]=="continuous" or (a.bits or 32)==32 else "not_required_at_this_code_length"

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
	if a.mode == "check" and not plan["blocked"]:
		from tools.data_access.fixed_splits import validate_splits
		validate_splits(dataset_paths(a.dataset, protocol=a.protocol)["splits"], a.dataset, protocol=a.protocol)
	if a.mode in ("plan", "check"):
		plan["status"] = "blocked" if problems else "resources_present"
		print(json.dumps(plan, ensure_ascii = False, indent = 2))
		if a.mode == "check" and problems: raise SystemExit(2)
		return
	if problems: p.error("\n".join(problems))
	c = settings(a.protocol)
	# 训练前再核验选定协议的全部折
	from tools.data_access.fixed_splits import validate_splits
	splits = dataset_paths(a.dataset, protocol=a.protocol)["splits"]
	validate_splits(splits, a.dataset, protocol=a.protocol)
	out = Path(plan["output"]);
	out.mkdir(parents = True, exist_ok = False)
	for directory in plan.get("create_directories", []):
		Path(directory).mkdir()
	env = os.environ.copy()
	env["ZS_CMR_PROTOCOL"] = a.protocol
	env["PYTHONPATH"] = str(c["root"]) + os.pathsep + env.get("PYTHONPATH", "")
	for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
		env[key] = str(c["threads"])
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
