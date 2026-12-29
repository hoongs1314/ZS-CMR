"""MDVAE 固定协议全折训练和全量编码；不根据查询指标选择模型。"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from data_gzsl import Dataset, sha, array_sha
from mdvae_model import MDVAE


def train(args):
	output = Path(args.output);
	output.mkdir(parents = True, exist_ok = False)
	random.seed(args.seed);
	np.random.seed(args.seed);
	torch.manual_seed(args.seed)
	torch.set_num_threads(2)
	if args.device.startswith('cuda'):
		torch.cuda.set_device(torch.device(args.device))
		torch.cuda.manual_seed_all(args.seed)
		torch.backends.cuda.matmul.allow_tf32 = False
		torch.backends.cudnn.allow_tf32 = False
	d = Dataset(args.dataset, args.fold, getattr(args, 'features', None))
	model = MDVAE(len(d.seen), input_dims = d.input_dims, latent = args.latent).to(args.device)
	initial = { k: v.detach().cpu().clone() for k, v in model.named_parameters() }
	optimizer = torch.optim.Adam(model.parameters(), lr = 0.0002, betas = (0.5, 0.999))
	rng = np.random.default_rng(args.seed)
	history = [];
	start = time.time();
	total_steps = 0
	source_sha = { f.name: sha(f) for f in Path(__file__).parent.glob('*.py') }
	config = vars(args) | dict(
		input = d.feature_info, input_dims = list(d.input_dims), features_directory = str(d.features),
		feature_report_sha256 = sha(d.features / 'report.json'), learning_rate = 0.0002, betas = [0.5, 0.999],
		weights = model.weights, classification = 'random shared positive class; CE; labels preserved',
		retrieval = 'invariant mean only; cosine', source_sha256 = source_sha
		)
	(output / 'config.json').write_text(json.dumps(config, indent = 2))
	for epoch in range(args.epochs):
		model.train();
		order = rng.permutation(d.train);
		terms = { };
		count = 0
		# 保留最后一批，完整覆盖训练锚点。
		for offset in range(0, len(order), args.batch_size):
			anchors = order[offset:offset + args.batch_size]
			if len(anchors) < 2:
				raise ValueError('BatchNorm 训练末批必须至少2条；请改 batch size')
			x, y, target, partners = d.paired(anchors, rng)
			x = torch.from_numpy(x).to(args.device);
			y = torch.from_numpy(y).to(args.device)
			target = torch.from_numpy(target).long().to(args.device)
			losses = model(x, y, target)
			assert all(torch.isfinite(v).all() for v in losses.values()), 'Non-finite loss'
			optimizer.zero_grad(set_to_none = True);
			losses['total'].backward()
			assert all(
				p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
				), 'Missing/nonfinite gradient'
			if total_steps == 0:
				grads = { name: float(sum(p.grad.detach().abs().sum().item() for p in module.parameters())) for name, module in
									model.named_children() }
				assert all(v > 0 for v in grads.values()), grads
				(output / 'gradient_check.json').write_text(json.dumps(grads, indent = 2))
			optimizer.step();
			total_steps += 1
			count += len(anchors)
			for k, v in losses.items(): terms[k] = terms.get(k, 0) + v.item() * len(anchors)
		row = dict(
			epoch = epoch + 1, steps = total_steps, samples = count, anchor_rows_sha256 = array_sha(d.rows[order]),
			**{ k: v / count for k, v in terms.items() }
			)
		history.append(row);
		print(json.dumps(row), flush = True)
	assert all(torch.isfinite(p).all() for p in model.parameters())
	changes = { name: sum(
		float((p.detach().cpu() - initial[k]).abs().sum()) for k, p in model.named_parameters() if k.startswith(name + '.')
		) for name, _ in model.named_children() }
	assert all(v > 0 for v in changes.values()), changes
	checkpoint = output / 'model.pt'
	torch.save(
		dict(model = model.state_dict(), config = config, optimizer = optimizer.state_dict(), epochs = args.epochs),
		checkpoint
		)
	model.eval()
	restored = MDVAE(len(d.seen), input_dims = d.input_dims, latent = args.latent).to(args.device)
	restored.load_state_dict(torch.load(checkpoint, map_location = args.device)['model']);
	restored.eval()
	with torch.no_grad():
		test = torch.tensor(np.asarray(d.image[d.query[:8]]), device = args.device)
		assert torch.equal(model.encode_image(test), restored.encode_image(test))
	del restored, optimizer, initial
	embeddings = { }
	with torch.no_grad():
		for modality in ('image', 'text'):
			feature = getattr(d, modality);
			encode = getattr(model, 'encode_' + modality)
			result = np.empty((len(d.rows), args.latent), np.float32)
			for i in range(0, len(result), 512):
				x = torch.tensor(np.asarray(feature[i:i + 512]), device = args.device)
				result[i:i + 512] = encode(x).cpu().numpy()
			assert np.isfinite(result).all() and np.all(np.linalg.norm(result, axis = 1) > 0)
			embeddings[modality] = result
	gallery = d.gallery[np.argsort(d.rows[d.gallery])]
	saved = dict(query_rows=d.rows[d.query], gallery_rows=d.rows[gallery], train_rows=d.rows[d.train])
	if hasattr(d, "excluded"):
		saved["excluded_rows"] = d.rows[d.excluded]
	for mod, e in embeddings.items():
		saved['train_' + mod + '_embeddings'] = e[d.train]
		if hasattr(d, 'excluded'):
			saved['excluded_' + mod + '_embeddings'] = e[d.excluded]
		saved['query_' + mod + '_embeddings'] = e[d.query]
		saved['gallery_' + mod + '_embeddings'] = e[gallery]
	np.savez(output / 'embeddings.npz', **saved)
	report = dict(
		complete = True, epochs = args.epochs, steps = total_steps, train_samples = len(d.train),
		query = len(d.query), gallery = len(gallery), history = history, module_parameter_changes = changes,
		checkpoint_reload_exact = True, checkpoint_sha256 = sha(checkpoint), elapsed_seconds = time.time() - start,
		device = args.device,
		peak_cuda_allocated_mb = torch.cuda.max_memory_allocated() / 2 ** 20 if args.device.startswith('cuda') else 0
		)
	(output / 'training_report.json').write_text(json.dumps(report, indent = 2))
	print(
		json.dumps(
			{
				'training_complete': args.dataset, 'fold': args.fold, 'steps': total_steps, 'elapsed': report['elapsed_seconds']
			}
			), flush = True
		)


if __name__ == '__main__':
	p = argparse.ArgumentParser();
	p.add_argument('--dataset', required = True, choices = ['nuswide', 'coco2017', 'mirflickr'])
	p.add_argument('--fold', type = int, choices=(1,2,3,4), required = True);
	p.add_argument('--epochs', type = int, required = True)
	p.add_argument('--device', default = 'cuda:0');
	p.add_argument('--seed', type = int, default = 2026)
	p.add_argument('--latent', type = int, default = 64);
	p.add_argument('--batch-size', type = int, default = 64)
	p.add_argument('--features', help = '独立特征目录；省略沿用 CLIP B/16')
	p.add_argument('--output', required = True);
	args = p.parse_args()
	assert args.epochs > 0 and args.latent > 0 and args.batch_size > 1
	train(args)
