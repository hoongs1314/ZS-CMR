"""复用已存编码，核对统一库指标并计算表格既有分域 AP@50。"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

root = Path('/home/gmn/codes/ZS-CMR/AG-MIH-reproduce/runs/full_nuswide_coco_gpu1_20261107_074928_303140')
splits = Path('/home/gmn/datasets/processed/nuswide_gzsl_v2')
torch.cuda.set_device(1)
torch.set_num_threads(1)
device = 'cuda:1'
labels = np.load(splits / 'labels_task.npy')
manifest = json.loads((root / 'run_manifest.json').read_text())
records = []
for fold in (1, 2, 3):
	directory = root / 'nuswide' / f'fold_{fold}'
	stages = [s for s in manifest['steps'] if s['dataset'] == 'nuswide' and s['fold'] == fold]
	assert len(stages) == 2 and all(s['exit_code'] == 0 for s in stages)
	epochs = [json.loads(x) for x in (directory / 'train.jsonl').read_text().splitlines()]
	assert [x['epoch'] for x in epochs] == list(range(1, 41))
	assert all(x['samples'] == 5000 and np.isfinite(x['total']) for x in epochs)
	metrics = json.loads((directory / 'evaluation/metrics.json').read_text())
	data = np.load(directory / 'evaluation/codes_and_ranks.npz')
	split = np.load(splits / f'fold_{fold}.npz')
	qr, gr = data['query_rows'], data['gallery_rows']
	assert np.array_equal(qr, split['query']) and np.array_equal(gr, split['gallery'])
	assert np.all(np.diff(gr) > 0)
	ql, gl = labels[qr], labels[gr]
	qs, qu = ql[:, split['seen_columns']].any(1), ql[:, split['unseen_columns']].any(1)
	gu = gl[:, split['unseen_columns']].any(1)
	groups = { 'pure_seen': qs & ~qu, 'pure_unseen': qu & ~qs, 'mixed': qs & qu }
	result = {
		'fold': fold, 'unified': { }, 'domain': { },
		'metrics_sha256': hashlib.sha256((directory / 'evaluation/metrics.json').read_bytes()).hexdigest()
	}
	for direction, qname, gname in [
		('I2T', 'query_image_code_sums', 'gallery_text_codes'), ('T2I', 'query_text_codes', 'gallery_image_code_sums')
	]:
		q = torch.as_tensor(data[qname], dtype = torch.float32, device = device)
		g = torch.as_tensor(data[gname], dtype = torch.float32, device = device)
		qlabels = torch.as_tensor(ql, dtype = torch.float32, device = device)
		glabels = torch.as_tensor(gl, dtype = torch.float32, device = device)
		unified = [];
		domain = []
		for start in range(0, len(q), 16):
			end = min(start + 16, len(q))
			scores = q[start:end] @ g.T
			relevant = qlabels[start:end] @ glabels.T > 0
			rank = torch.argsort(scores, dim = 1, descending = True, stable = True)[:, :50]
			assert np.array_equal(rank.cpu().numpy(), data[direction + '_top50_positions'][start:end])
			hit = relevant.gather(1, rank).double()
			precision = hit.cumsum(1) / torch.arange(1, 51, device = device)
			ap = (precision * hit).sum(1) / relevant.sum(1).clamp(min = 1, max = 50)
			unified.extend(ap.cpu().tolist())
			mask = torch.as_tensor(qu[start:end, None] == gu[None, :], device = device)
			rank = torch.argsort(scores.masked_fill(~mask, float('-inf')), dim = 1, descending = True, stable = True)[:, :50]
			hit = relevant.gather(1, rank).double()
			ap = (hit.cumsum(1) / torch.arange(1, 51, device = device) * hit).sum(1) / hit.sum(1).clamp(min = 1)
			domain.extend(ap.cpu().tolist())
		unified = np.asarray(unified);
		domain = np.asarray(domain)
		result['unified'][direction] = { name: float(unified[mask].mean()) for name, mask in groups.items() }
		for name, value in result['unified'][direction].items():
			assert abs(value - metrics['results'][direction][name]['map']) < 1e-10
		result['domain'][direction] = { 'closed': float(domain[~qu].mean()), 'open': float(domain[qu].mean()) }
		del q, g, qlabels, glabels
	records.append(result)
	print('FOLD_VERIFIED', fold, flush = True)
means = {
	protocol: { d: { key: float(np.mean([x[protocol][d][key] for x in records])) for key in records[0][protocol][d] } for
							d in ['I2T', 'T2I'] } for protocol in ['unified', 'domain'] }
report = {
	'dataset': 'nuswide', 'bits': 32, 'folds': records, 'means': means, 'source': str(root),
	'domain_protocol': 'R2: pure seen -> pure seen; any unseen -> any unseen; any task label overlap; AP@50 denominator=hits in top50; zero hits=0',
	'unified_protocol': 'pure_seen/pure_unseen/mixed -> full gallery; any task label overlap; AP@50 denominator=min(50,total relevant); equal fold mean',
	'all_saved_unified_rankings_exact': True
}
print('RESULT_JSON', json.dumps(report), flush = True)
