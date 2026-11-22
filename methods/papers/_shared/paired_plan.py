
def make_plan(a, context):
	method = context.method
	c = context.c
	d = context.d
	trainout = context.trainout
	py = context.py
	required = context.required
	if not a.device.startswith('cuda:'):
		raise ValueError(method + ' 的当前训练实现需要 CUDA 设备')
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
	return commands
