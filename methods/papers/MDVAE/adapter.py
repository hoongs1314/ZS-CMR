from pathlib import Path

def add_arguments(p):
	p.add_argument("--epochs", type = int)
	p.add_argument("--batch-size", type = int)
	p.add_argument(
		"--features", type = lambda x: Path(x).expanduser().resolve(),
		help = "MDVAE 独立特征目录；默认复用 CLIP B/16"
		)


def make_plan(a, context):
	method = context.method
	d = context.d
	spec = context.spec
	trainout = context.trainout
	cmd = context.cmd
	evaluate = context.evaluate
	required = context.required
	result = context.result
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
	return commands
