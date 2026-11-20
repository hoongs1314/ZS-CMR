"""固定三折训练→全量连续编码→连续检索；每次单折，失败保留现场。"""
import sys
from pathlib import Path as _RuntimePath

sys.path.insert(
	0, str(
		next(p for p in _RuntimePath(__file__).resolve().parents if (p / '零样本跨模态检索固定实验指导方案.md').is_file())
		)
	)
from tools.runtime.config import settings
import argparse, json, math, sys, time, random, faulthandler

faulthandler.enable(all_threads = True)
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3];
sys.path.insert(0, str(ROOT));
sys.path.insert(0, str(ROOT / 'methods/papers'))
from tools.experiments.depro_puxim.recovery import save_recovery, restore_recovery
from tools.experiments.depro_puxim.data import Corpus, digest


def seed_all(seed):
	random.seed(seed);
	np.random.seed(seed);
	torch.manual_seed(seed);
	torch.cuda.manual_seed_all(seed)
	torch.backends.cuda.matmul.allow_tf32 = False;
	torch.backends.cudnn.allow_tf32 = False
	torch.backends.cudnn.benchmark = False


def sample_pk(corpus, rng, p = 6, k = 4):
	selected = rng.choice(corpus.seen, min(p, len(corpus.seen)), replace = False)
	rows = []
	for c in selected:
		choices = corpus.train[corpus.labels[corpus.train, c] > 0]
		rows.extend(rng.choice(choices, k, replace = len(choices) < k).tolist())
	return np.asarray(rows, dtype = np.int64)


def encode_all(model, corpus, tokenize, out, device, batch = 16):
	model.eval();
	arrays = { };
	beg = time.time()
	with torch.inference_mode():
		for start in range(0, len(corpus.rows), batch):
			rows = corpus.rows[start:start + batch]
			image = torch.stack([corpus.image(r) for r in rows]).to(device)
			with torch.autocast('cuda', dtype = torch.bfloat16):
				im = model.encode(image, 'image')
			image_vec = im.float().cpu().numpy();
			text_vec = []
			counts = [len(corpus.texts[int(r)]) for r in rows]
			texts = [t for r in rows for t in corpus.texts[int(r)]]
			encoded = []
			for offset in range(0, len(texts), batch):
				ts = tokenize(texts[offset:offset + batch], truncate = True).to(device)
				with torch.autocast('cuda', dtype = torch.bfloat16): tv = model.encode(ts, 'text')
				encoded.append(tv.float())
			encoded = torch.cat(encoded);
			offset = 0
			for count in counts:
				# 全部 captions 分别编码后平均，不把随机单条描述当成正式样本表示。
				tv = encoded[offset:offset + count].mean(0);
				offset += count
				tv = tv / tv.norm().clamp_min(1e-12);
				text_vec.append(tv.cpu().numpy())
			if not arrays:
				for name in ['image', 'text']: arrays[name] = np.lib.format.open_memmap(
					out / (name + '.npy'), mode = 'w+', dtype = 'float32', shape = (
						len(corpus.rows), image_vec.shape[1]
					)
					)
			arrays['image'][start:start + len(rows)] = image_vec;
			arrays['text'][start:start + len(rows)] = np.stack(text_vec)
			if start % 1024 == 0: print(
				'ENCODE', start, len(corpus.rows), 'seconds', round(time.time() - beg, 1), flush = True
				)
	for v in arrays.values(): v.flush();assert np.isfinite(v).all()
	np.save(out / 'rows.npy', corpus.rows)


def main():
	p = argparse.ArgumentParser();
	p.add_argument('--method', choices = ['DePro', 'PuXIM'], required = True);
	p.add_argument('--dataset', choices = ['mirflickr', 'coco2017', 'nuswide'], required = True);
	p.add_argument('--fold', type = int, choices = [1, 2, 3], required = True)
	p.add_argument('--weights', type = Path, default = (settings()['clip']));
	p.add_argument('--device', default = 'cuda:0');
	p.add_argument('--output', type = Path, required = True);
	p.add_argument('--smoke', action = 'store_true');
	p.add_argument('--resume', action = 'store_true');
	p.add_argument('--seed', type = int, default = settings()['seed']);
	a = p.parse_args()

	if a.output.exists() and not a.resume: raise FileExistsError(a.output)
	if a.resume: assert (a.output / 'recovery.pt').is_file() and not (a.output / 'results.json').exists()
	guide = ROOT / '零样本跨模态检索固定实验指导方案.md'
	assert digest(a.weights) == '5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f'
	seed_all(a.seed);
	rng = np.random.default_rng(a.seed);
	corpus = Corpus(a.dataset, a.fold)
	if a.method == 'DePro':
		from DePro.model_ml import DeProML, clip
		model = DeProML(a.weights, [corpus.classes[c] for c in corpus.seen], a.device).to(a.device);
		epochs = 10;
		lr = 1e-3;
		decay = 0.;
		batch = 24;
		accum = 1
	else:
		# PuXIM 图文适配只向类别原型模块提供本折已见类，样本文本另由 Corpus 读取。
		from PuXIM.model_ml import PuXIMML, clip
		model = PuXIMML(a.weights, [corpus.classes[c] for c in corpus.seen], a.device).to(a.device);
		# 固定 PuXIM 适配配置：40 轮、64 个图文对；训练结束后再独立编码和评价。
		epochs = 40;
		lr = 1e-5;
		decay = 1e-3;
		batch = 64;
		accum = 1
	a.output.mkdir(parents = True, exist_ok = a.resume)
	cfg = {
		'method': a.method + '-ML', 'dataset': a.dataset, 'fold': a.fold, 'seed': a.seed, 'epochs': epochs, 'lr': lr,
		'weight_decay': decay, 'train_pairs': 5000, 'batch_pairs': batch, 'gradient_accumulation': accum,
		'effective_batch_pairs': batch * accum, 'device': a.device, 'smoke': a.smoke,
		'precision': 'bf16 autocast; float32 master parameters',
		'selection': 'fixed paper configuration; no final-query early stopping', 'guide_sha256': digest(guide),
		'base_weights': str(a.weights), 'base_sha256': digest(a.weights), 'provenance': corpus.provenance(),
		'status': 'running'
	}
	cfg['stage'] = 1;
	cfg['representation'] = 'continuous_cosine'
	cfg['code_sha256'] = { str(f.relative_to(ROOT)): digest(f) for folder in [
		ROOT / 'methods/papers' / a.method, ROOT / 'tools/experiments/depro_puxim', ROOT / 'evaluation/metrics'
	] for f in folder.rglob('*.py') if '__pycache__' not in f.parts }
	if a.resume:
		previous = json.loads((a.output / 'run.json').read_text())
		for key in [
			'method', 'dataset', 'fold', 'seed', 'epochs', 'lr', 'batch_pairs', 'guide_sha256', 'base_sha256', 'provenance',
			'code_sha256'
		]: assert previous[key] == cfg[key], key
	(a.output / 'run.json').write_text(json.dumps(cfg, indent = 2))
	optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr = lr, weight_decay = decay)
	scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs) if a.method == 'DePro' else None
	print('MODEL', a.method, 'trainable', sum(p.numel() for p in model.parameters() if p.requires_grad), flush = True)
	identity = { k: cfg[k] for k in [
		'method', 'dataset', 'fold', 'seed', 'epochs', 'lr', 'batch_pairs', 'guide_sha256', 'base_sha256', 'provenance',
		'code_sha256'
	] }
	start_epoch = restore_recovery(
		a.output / 'recovery.pt', model, optimizer, scheduler, rng, identity, a.device
		) if a.resume else 0
	started = time.time();
	logs = (a.output / ('train_resume_' + str(start_epoch) + '.jsonl' if a.resume else 'train.jsonl')).open('w');
	first_parameters = { n: p.detach().clone() for n, p in model.named_parameters() if
											 p.requires_grad } if a.smoke else None
	for epoch in range(start_epoch, 1 if a.smoke else epochs):
		model.train();
		sums = { };
		steps = 1 if a.smoke else math.ceil(5000 / batch)
		for step in range(steps):
			if a.method == 'DePro':
				rows = sample_pk(corpus, rng)
			else:
				# 成对选择标签不相交的样本，保证每个 anchor 至少有一个真实负例。
				# 每次先选一个训练样本，再配一个标签不相交样本，保证批内负例存在。
				rows = []
				for _ in range(batch // 2):
					first = int(rng.choice(corpus.train));
					y = corpus.labels[first, corpus.seen]
					candidates = corpus.train[(corpus.labels[corpus.train][:, corpus.seen] * y).sum(1) == 0]
					rows.extend([first, int(rng.choice(candidates))])
				rows = np.asarray(rows)
			image, tokens, labels = corpus.batch(rows, clip.tokenize, a.device, train = True, rng = rng)
			if step % accum == 0: optimizer.zero_grad(set_to_none = True)
			with torch.autocast('cuda', dtype = torch.bfloat16):
				loss, parts = model.loss(image, tokens, labels)
			if not torch.isfinite(loss): raise FloatingPointError('Nonfinite training loss')
			group_size = min(accum, steps - (step // accum) * accum)
			(loss / group_size).backward()
			if any(
				p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()
				): raise FloatingPointError('Nonfinite gradient')
			if (step + 1) % accum == 0 or step + 1 == steps: optimizer.step()
			record = {
				'epoch': epoch + 1, 'step': step + 1, 'total': float(loss.detach()),
				**{ k: float(v.detach()) for k, v in parts.items() }
			}
			logs.write(json.dumps(record) + '\n');
			logs.flush()
			if step % 20 == 0: print(record, flush = True)
		if scheduler: scheduler.step()
		if not a.smoke and (epoch + 1) % 5 == 0 and epoch + 1 < epochs:
			save_recovery(a.output / 'recovery.pt', model, optimizer, scheduler, rng, epoch + 1, identity, a.device)
			print('RECOVERY_SAVED', epoch + 1, flush = True)
		print('EPOCH_COMPLETE', epoch + 1, 'seconds', round(time.time() - started, 1), flush = True)
	logs.close()
	model.eval()
	if a.smoke:
		with torch.inference_mode(), torch.autocast('cuda', dtype = torch.bfloat16):
			q = model.encode(image[:2], 'image');
			single = model.encode(image[:1], 'image');
			t = model.encode(tokens[:2], 'text');
			tsingle = model.encode(tokens[:1], 'text')
		assert q.shape == t.shape and torch.isfinite(q).all() and torch.isfinite(t).all()
		# 独立编码须不受同批其他样本影响；bf16 的矩阵核舍入允许小数值差异。
		error = max(float((q[:1] - single).abs().max()), float((t[:1] - tsingle).abs().max()));
		assert error < .02, error
		changed = [n for n, p in model.named_parameters() if
							 n in first_parameters and not torch.equal(first_parameters[n], p.detach())]
		assert changed, 'No trainable parameter updated'
		prefixes = ['text_asp.', 'visual_udp.', 'class_prompt.'] if a.method == 'DePro' else [
			'student.', 'decoder.', 'text_to_patch.'
		]
		for prefix in prefixes: assert any(n.startswith(prefix) for n in changed), f'No update in {prefix}'
		if a.method == 'PuXIM': assert all(p.grad is None for p in model.teacher.parameters())
		# 验证增量检查点能恢复预测；同时保存 buffer，避免随机/派生状态丢失。
		state = { n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad }
		buffers = { n: b.detach().cpu() for n, b in model.named_buffers() }
		torch.save({ 'trainable_parameters': state, 'buffers': buffers }, a.output / 'smoke_delta.pt')
		loaded = torch.load(a.output / 'smoke_delta.pt', map_location = 'cpu')
		model.load_state_dict({ **loaded['trainable_parameters'], **loaded['buffers'] }, strict = False)
		with torch.inference_mode(), torch.autocast('cuda', dtype = torch.bfloat16):
			restored = model.encode(image[:2], 'image')
		assert torch.allclose(q, restored, atol = 1e-5, rtol = 1e-5), 'Checkpoint roundtrip mismatch'
		# 临时权重只服务保存/加载验证，通过后立即清理，避免占用训练空间。
		(a.output / 'smoke_delta.pt').unlink()
		result = {
			'passed': True, 'independent_batch_max_error': error, 'changed_parameter_tensors': len(changed),
			'shape': list(q.shape), 'peak_cuda_bytes': torch.cuda.max_memory_allocated(a.device)
		}
		(a.output / 'smoke.json').write_text(json.dumps(result, indent = 2));
		cfg['status'] = 'smoke_passed';
		(a.output / 'run.json').write_text(json.dumps(cfg, indent = 2));
		print(result);
		return
	# 保存可训练参数增量；重建依赖固定且验过签名的原始CLIP权重，避免每折重复存储。
	delta = { n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad }
	torch.save(
		{
			'trainable_parameters': delta, 'buffers': { n: b.detach().cpu() for n, b in model.named_buffers() }, 'config': cfg
		}, a.output / 'model_delta.pt'
		)
	# 最终模型已保存后，优化器恢复文件不再需要；只清理本入口生成的临时恢复状态。
	if (a.output / 'recovery.pt').exists(): (a.output / 'recovery.pt').unlink()
	encode_all(model, corpus, clip.tokenize, a.output, a.device)
	cfg.update(status = 'encoded', checkpoint_sha256 = digest(a.output / 'model_delta.pt'))
	(a.output / 'run.json').write_text(json.dumps(cfg, indent = 2))
	del optimizer, model;
	torch.cuda.empty_cache()
	from evaluation.evaluate_features import evaluate_run
	evaluate_run(a.output, corpus.splits, a.dataset, a.fold, a.method + '-ML', a.output / 'continuous', a.device, a.seed)
	cfg.update(
		status = 'complete', elapsed_seconds = time.time() - started,
		checkpoint_sha256 = digest(a.output / 'model_delta.pt'), peak_cuda_bytes = torch.cuda.max_memory_allocated(a.device)
		)
	(a.output / 'run.json').write_text(json.dumps(cfg, indent = 2));
	print('COMPLETE', a.output, flush = True)


if __name__ == '__main__': main()
