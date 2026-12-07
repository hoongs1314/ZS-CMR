
def make_plan(a, context):
	method = context.method
	d = context.d
	spec = context.spec
	trainout = context.trainout
	cmd = context.cmd
	required = context.required
	if not a.device.startswith('cuda:'):
		raise ValueError(method + ' 的当前训练实现需要 CUDA 设备')
	required += [d["heads"] / "metadata.json", d["heads"] / "report.json", d["heads"] / "features"]
	mixup = getattr(a, "token_mixup", "linear")
	label = method if mixup == "linear" else f"{method}-{mixup}"
	context.result["method"] = label
	commands = [
		cmd(
			spec["folder"] + "/main_gzsl.py", "--mode", "train", "--features", d["heads"],
			"--splits", d["splits"], "--output", trainout, "--fold", a.fold, "--bits", a.bits or 32,
			"--seed", a.seed, "--device", a.device, "--epochs", a.epochs or (100 if a.dataset == "coco2017" else 10),
			"--batch-size", a.batch_size or 128, "--token-mixup", mixup
			)
	]
	commands.append(context.evaluator + [
		"-m", "tools.runtime.evaluate_hash", "--source", str(trainout / "hash_codes.npz"),
		"--splits", str(d["splits"]), "--dataset", a.dataset, "--fold", str(a.fold),
		"--method", label, "--seed", str(a.seed), "--device", a.device,
		"--output", str(context.out / "evaluation")
	])
	return commands


def prepare(dataset, c, d, py):
	return [
		py + [
			str(c["root"] / "methods/papers/MSIH/feature_prep/extract_msih_features.py"),
			"--input", str(d["base"]), "--splits", str(d["splits"]), "--image-root", str(d["images"]),
			"--checkpoint", str(c["clip"]), "--output", str(d["heads"]), "--device", c["device"]
		]
	]


def add_arguments(p):
	p.add_argument("--bits", type = int, choices = (8, 16, 32, 64, 128))
	p.add_argument("--token-mixup", choices=("linear", "random-head", "response-head"), default="linear")
	p.add_argument("--epochs", type = int)
	p.add_argument("--batch-size", type = int)
