import os
from tools.runtime.config import path

def make_plan(a, context):
	method = context.method
	d = context.d
	out = context.out
	spec = context.spec
	trainout = context.trainout
	evaluator = context.evaluator
	cmd = context.cmd
	required = context.required
	if a.device != 'cpu':
		raise ValueError(method + ' 的求解器使用 CPU，请指定 --device cpu')
	required += [d["attributes"]] + [d["tzshml"] / n for n in
																	 ("image.npy", "text.npy", "row_index.npy", "manifest.json")]
	commands = [
		cmd(
			spec["folder"] + "/run_fixed_fold.py", "--splits", d["splits"], "--features", d["tzshml"],
			"--attributes", d["attributes"], "--fold", a.fold, "--seed", a.seed, "--output", trainout,
			"--active-bits", a.active_bits or 2, "--batch-size", a.batch_size or 1024
			)
	]
	commands.append(
		evaluator + [
			"-m", "tools.runtime.evaluate_hash", "--source",
			str(trainout / 'codes.npz'),
			"--splits", str(d["splits"]), "--dataset", a.dataset, "--fold", str(a.fold),
			"--method", method, "--seed", str(a.seed), "--device", a.device, "--output", str(out / "evaluation")
		]
		)
	return commands


def prepare(dataset, c, d, py):
	command = py + [
		str(c["root"] / "methods/papers/TZSHML/build_attributes.py"),
		"--classes", str(d["splits"] / "classes.json"),
		"--vectors", str(path("GLOVE_VECTORS", c["weights"] / "glove.840B.300d.txt")),
		"--output", str(d["attributes"])
	]
	alias_key = "ATTRIBUTE_ALIASES_" + dataset.upper()
	if os.environ.get("ZS_CMR_" + alias_key):
		command += ["--aliases", str(path(alias_key, ""))]
	return [command]


def add_arguments(p):
	p.add_argument("--batch-size", type = int)
	p.add_argument("--active-bits", type = int, help = "仅 TZSHML 使用作者结构参数，不等同最终码长")
