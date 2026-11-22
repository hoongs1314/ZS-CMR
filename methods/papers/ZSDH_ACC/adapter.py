import os

def make_plan(a, context):
	method = context.method
	d = context.d
	folder = context.folder
	out = context.out
	trainout = context.trainout
	evaluator = context.evaluator
	required = context.required
	if a.device != 'cpu':
		raise ValueError(method + ' 的求解器使用 CPU，请指定 --device cpu')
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
	commands.append(
		evaluator + [
			"-m", "tools.runtime.evaluate_hash", "--source",
			str(trainout / 'codes.mat'),
			"--splits", str(d["splits"]), "--dataset", a.dataset, "--fold", str(a.fold),
			"--method", method, "--seed", str(a.seed), "--device", a.device, "--output", str(out / "evaluation")
		]
		)
	context.result["create_directories"] = [str(trainout)]
	return commands


def add_arguments(p):
	p.add_argument("--bits", type = int, choices = (8, 16, 32, 64, 128))
	p.add_argument("--epochs", type = int)
