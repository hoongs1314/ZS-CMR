
def make_plan(a, context):
	method = context.method
	d = context.d
	spec = context.spec
	trainout = context.trainout
	cmd = context.cmd
	evaluate = context.evaluate
	required = context.required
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
	return commands


def add_arguments(p):
	p.add_argument("--epochs", type = int)
	p.add_argument("--batch-size", type = int)
