import math


GAN_MODES = ("gan-add", "gan-replace")
RECONSTRUCTION_MODES = ("original", "no-cross-mse", *GAN_MODES)


def add_reconstruction_arguments(parser):
	"""注册重构对照参数。"""
	parser.add_argument("--reconstruction-mode", choices = RECONSTRUCTION_MODES, default = "original")
	parser.add_argument("--gan-weight", type = float, help = "GAN 组的对抗损失权重（默认 0.01）")


def reconstruction_options(args):
	"""解析并校验重构对照选项。"""
	mode = getattr(args, "reconstruction_mode", "original")
	weight = getattr(args, "gan_weight", None)
	if mode != "original" and getattr(args, "token_mixup", "linear") != "linear":
		raise ValueError("重构对照使用原版 linear token mixup")
	if mode in GAN_MODES:
		if weight is None:
			weight = 0.01
		if not math.isfinite(weight) or weight <= 0:
			raise ValueError("--gan-weight 必须是有限正数")
	elif weight is not None:
		raise ValueError("--gan-weight 仅用于 gan-add 和 gan-replace")
	return mode, weight


def make_plan(a, context):
	method = context.method
	d = context.d
	spec = context.spec
	trainout = context.trainout
	cmd = context.cmd
	required = context.required
	if not a.device.startswith('cuda:'):
		raise ValueError(method + ' 的当前训练实现需要 CUDA 设备')
	# 旧缓存可能只留下清单 此时只用冻结主干和当前协议的原始图文
	cached = context.result.get("protocol", "v2") == "v2" and (d["heads"] / "features").is_dir()
	if cached:
		required += [d["heads"] / name for name in ("metadata.json","report.json","features","splits/classes.json")]
	else:
		required += [context.c["clip"], d["images"], d["base"]/"samples.jsonl", d["base"]/"texts.jsonl"]
	context.result["head_source"] = "cache" if cached else "stream"
	mixup = getattr(a, "token_mixup", "linear")
	label = method if mixup == "linear" else f"{method}-{mixup}"
	reconstruction_mode, gan_weight = reconstruction_options(a)
	reconstruction_args = []
	if reconstruction_mode != "original":
		label = f"{method}-{reconstruction_mode}"
		reconstruction_args = ["--reconstruction-mode", reconstruction_mode]
		if gan_weight is not None:
			reconstruction_args += ["--gan-weight", gan_weight]
	context.result["method"] = label
	commands = [
		cmd(
			spec["folder"] + "/main_gzsl.py", "--mode", "train", "--features", d["heads"], "--head-source", context.result["head_source"],
			"--splits", d["splits"], "--output", trainout, "--fold", a.fold, "--bits", a.bits or 32,
			"--seed", a.seed, "--device", a.device, "--epochs", a.epochs or (100 if a.dataset == "coco2017" else 10),
			"--batch-size", a.batch_size or 128, "--token-mixup", mixup, *reconstruction_args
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
	p.add_argument("--bits", type = int, choices = (16, 32, 64, 128))
	p.add_argument("--token-mixup", choices=("linear", "random-head", "response-head"), default="linear")
	p.add_argument("--epochs", type = int)
	p.add_argument("--batch-size", type = int)
	add_reconstruction_arguments(p)
