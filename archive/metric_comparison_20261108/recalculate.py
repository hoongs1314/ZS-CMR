"""Reuse saved codes/embeddings. Recompute full-gallery AP and P@50, no training."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/home/gmn/codes/ZS-CMR')
SPLITS = Path('/home/gmn/datasets/processed')
FIELDS = ['map_all', 'map50_capped', 'p50', 'positive_count']


def sha(p):
	h = hashlib.sha256()
	with Path(p).open('rb') as f:
		for b in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(b)
	return h.hexdigest()


def dump(p, x):
	t = p.with_suffix('.tmp');
	t.write_text(json.dumps(x, indent = 2));
	t.replace(p)


def cpu_reference(q, g, ql, gl, cols):
	rank = np.argsort(-(q.astype(np.float32) @ g.astype(np.float32).T), kind = 'stable')
	hit = (gl[:, cols] @ ql[cols] > 0)[rank]
	total = int(hit.sum());
	positions = np.flatnonzero(hit) + 1
	ap = float(np.sum(np.arange(1, len(positions) + 1, dtype = np.float64) / positions) / total) if total else 0.0
	hp = positions[positions <= 50]
	old = float(np.sum(np.arange(1, len(hp) + 1, dtype = np.float64) / hp) / min(50, total)) if total else 0.0
	return np.array([ap, old, float(hit[:50].mean()), total]), rank[:50]


@torch.inference_mode()
def evaluate(q, g, ql, gl, seen, unseen, device, batch = 32):
	qt = torch.as_tensor(q, dtype = torch.float32, device = device)
	gt = torch.as_tensor(g, dtype = torch.float32, device = device)
	qlt = torch.as_tensor(ql, dtype = torch.float32, device = device)
	glt = torch.as_tensor(gl, dtype = torch.float32, device = device)
	n = len(g);
	ids = torch.arange(n, device = device, dtype = torch.int32)
	positions = torch.arange(1, n + 1, device = device, dtype = torch.float64)
	scopes = { 'overall': np.arange(ql.shape[1]), 'seen_semantics': seen, 'unseen_semantics': unseen }
	values = { k: [] for k in scopes };
	top = []
	for start in range(0, len(q), batch):
		end = min(len(q), start + batch)
		score = qt[start:end] @ gt.T
		# Exact integer Hamming order, ascending global row index for ties.
		keys = (q.shape[1] - score.to(torch.int32)) * (n + 1) + ids
		rank = torch.argsort(keys, dim = 1)
		top.append(rank[:, :50].cpu().numpy())
		for name, cols in scopes.items():
			rel = (qlt[start:end, cols] @ glt[:, cols].T) > 0
			hit = rel.gather(1, rank)
			total = hit.sum(1)
			prefix = hit.cumsum(1, dtype = torch.int32)
			contributions = (prefix.to(torch.float64) / positions) * hit
			full = contributions.sum(1) / total.clamp_min(1)
			old = contributions[:, :50].sum(1) / total.clamp(min = 1, max = 50)
			p = hit[:, :50].sum(1).to(torch.float64) / min(50, n)
			values[name].append(torch.stack([full, old, p, total], dim = 1).cpu().numpy())
	values = { k: np.concatenate(v) for k, v in values.items() }
	top = np.concatenate(top)
	# Independent CPU reference on real queries: full ordering, AP and first 50.
	errors = []
	for row in sorted(set([0, len(q) // 2, len(q) - 1])):
		for name, cols in scopes.items():
			ref, ranking = cpu_reference(q[row], g, ql[row], gl, cols)
			assert np.array_equal(ranking, top[row]), ('ranking', row)
			err = float(np.max(np.abs(ref - values[name][row])))
			assert err < 1e-10, (name, row, ref, values[name][row])
			errors.append(err)
	qs = ql[:, seen].any(1);
	qu = ql[:, unseen].any(1)
	masks = {
		'overall': np.ones(len(q), bool), 'seen_semantics': qs, 'unseen_semantics': qu,
		'pure_seen': qs & ~qu, 'pure_unseen': qu & ~qs, 'mixed': qs & qu
	}
	result = { }
	for name, mask in masks.items():
		v = values[name if name in scopes else 'overall'][mask]
		result[name] = dict(
			queries = int(mask.sum()), zero_positive_queries = int((v[:, 3] == 0).sum()),
			**{ f: float(v[:, i].mean()) if len(v) else None for i, f in enumerate(FIELDS[:3]) }
			)
	return result, values, top, dict(checks = len(errors), max_error = max(errors))


def self_test(device):
	# Includes ties, no-positive queries, one hit at rank 1 and 60, mixed labels.
	q = np.ones((4, 8), np.int8);
	g = np.ones((60, 8), np.int8)
	ql = np.eye(4, dtype = np.float32);
	ql[3, 0] = 1
	gl = np.zeros((60, 4), np.float32);
	gl[0, 0] = 1;
	gl[-1, 0] = 1;
	gl[1:4, 1] = 1
	r, v, t, a = evaluate(q, g, ql, gl, np.array([0, 1]), np.array([2, 3]), device, batch = 2)
	assert abs(v['overall'][0, 0] - (1 + 2 / 60) / 2) < 1e-12
	assert abs(v['overall'][0, 1] - .5) < 1e-12
	assert v['overall'][2, 0] == 0 and r['overall']['zero_positive_queries'] == 1
	assert np.array_equal(t[0], np.arange(50))
	print('SELF_TEST PASS', flush = True)


def load_job(job):
	folder = Path(job['folder']);
	kind = job['kind'];
	bits = job['bits']
	files = []
	if kind == 'msih':
		f = folder / 'hash_codes.npz';
		z = dict(np.load(f, allow_pickle = False));
		files = [f, folder / 'metrics.json', folder / 'run.json']
		old = json.loads((folder / 'metrics.json').read_text())
		reference = { d: old[d] for d in ['I2T', 'T2I'] }
		arrays = { k: z[k] for k in ['query_image', 'query_text', 'gallery_image', 'gallery_text'] }
	elif kind == 'jfse':
		f = folder / 'codes.npz'
		with np.load(f, allow_pickle = False) as zfile:
			z = { k: zfile[k] for k in ['query_rows', 'gallery_rows'] }
			arrays = { k: zfile[k + '_codes'] for k in ['query_image', 'query_text', 'gallery_image', 'gallery_text'] }
		files = [f, folder / 'hash_projection.npy', folder / 'metrics.json']
		reference = { d: job['reference'][dn] for d, dn in [('I2T', 'image_to_text'), ('T2I', 'text_to_image')] }
	else:
		f = folder / 'embeddings.npz';
		projection = folder / f'projection_{bits}bit.npy'
		z = dict(np.load(f, allow_pickle = False));
		p = np.load(projection, allow_pickle = False)
		arrays = { k: np.where(z[k + '_embeddings'] @ p > 0, 1, -1).astype(np.int8) for k in
							 ['query_image', 'query_text', 'gallery_image', 'gallery_text'] }
		files = [f, projection, folder / 'metrics.json', folder / 'config.json']
		reference = { d: job['reference'][dn] for d, dn in [('I2T', 'image_to_text'), ('T2I', 'text_to_image')] }
	# Sort the saved identifiers and codes together, never regenerate split membership.
	for subset in ['query', 'gallery']:
		order = np.argsort(z[subset + '_rows']);
		z[subset + '_rows'] = z[subset + '_rows'][order]
		for modality in ['image', 'text']:
			k = subset + '_' + modality;
			arrays[k] = arrays[k][order]
			assert arrays[k].shape == (len(order), bits) and np.isin(arrays[k], [-1, 1]).all()
	sd = SPLITS / (job['dataset'] + '_gzsl_v2')
	label_file = sd / 'labels_task.npy';
	split_file = sd / f"fold_{job['fold']}.npz"
	labels = np.load(label_file, allow_pickle = False);
	split = dict(np.load(split_file, allow_pickle = False))
	for subset in ['query', 'gallery']: assert np.array_equal(z[subset + '_rows'], np.sort(split[subset]))
	assert len(split['train']) == 5000 and not labels[split['train']][:, split['unseen_columns']].any()
	assert len(z['query_rows']) == 4000 and not np.intersect1d(z['query_rows'], z['gallery_rows']).size
	files += [label_file, split_file, sd / 'classes.json']
	return arrays, z, labels, split, reference, files


def main():
	pa = argparse.ArgumentParser();
	pa.add_argument('--plan', type = Path, required = True);
	pa.add_argument('--output', type = Path, required = True)
	pa.add_argument('--device', default = 'cuda:1');
	pa.add_argument('--limit', type = int);
	a = pa.parse_args()
	torch.set_num_threads(4);
	torch.backends.cuda.matmul.allow_tf32 = False
	a.output.mkdir(parents = True, exist_ok = True);
	self_test(a.device)
	plan = json.loads(a.plan.read_text());
	script_hash = sha(__file__);
	all_results = [];
	start = time.time()
	for i, job in enumerate(plan[:a.limit], 1):
		name = f"{job['method']}_{job['dataset']}_fold{job['fold']}_{job['bits']}bit"
		target = a.output / (name + '.json')
		if target.exists():
			result = json.loads(target.read_text());
			assert result['script_sha256'] == script_hash
			assert all(sha(p) == h for p, h in result['input_sha256'].items())
		else:
			arrays, z, labels, split, ref, files = load_job(job)
			fingerprints = { str(p): sha(p) for p in files }
			result = { k: job[k] for k in ['method', 'dataset', 'fold', 'bits'] }
			result.update(script_sha256 = script_hash, input_sha256 = fingerprints, directions = { }, audits = { })
			saved = { 'query_rows': z['query_rows'], 'gallery_rows': z['gallery_rows'] }
			for d, qm, gm in [('I2T', 'image', 'text'), ('T2I', 'text', 'image')]:
				metrics, vals, rank, audit = evaluate(
					arrays['query_' + qm], arrays['gallery_' + gm], labels[z['query_rows']], labels[z['gallery_rows']],
					split['seen_columns'], split['unseen_columns'], a.device
					)
				for group, new in metrics.items():
					old = ref[d][group]
					assert new['queries'] == old['queries'], (name, d, group, 'query count')
					assert new['zero_positive_queries'] == old['zero_positive_queries']
					if old['map'] is not None: assert abs(new['map50_capped'] - old['map']) < 1e-9, (
						name, d, group, new['map50_capped'], old['map']
					)
				result['directions'][d] = metrics;
				result['audits'][d] = audit
				for scope, v in vals.items(): saved[d + '_' + scope] = v
				saved[d + '_top50_gallery_positions'] = rank.astype(np.int32)
			assert all(sha(p) == h for p, h in fingerprints.items())
			np.savez_compressed(a.output / (name + '_queries.npz'), **saved)
			result['query_results_sha256'] = sha(a.output / (name + '_queries.npz'))
			dump(target, result)
		all_results.append(result)
		dump(
			a.output / 'status.json',
			dict(completed = i, total = len(plan), job = name, elapsed_seconds = time.time() - start)
			)
		print(f'{i}/{len(plan)} {name} old metrics matched, full AP verified; {time.time() - start:.1f}s', flush = True)
	dump(
		a.output / 'results.json', dict(
			complete = len(all_results) == len(plan), jobs = len(all_results), expected = len(plan), results = all_results,
			script_sha256 = script_hash, device = a.device, training = False, query_fields = FIELDS,
			protocol = dict(
				main = 'full-gallery AP / total relevant count', auxiliary = 'P@50',
				comparison = 'AP@50 / min(50,total relevant)',
				zero_positive = 'AP=0, included in mean', tie_break = 'ascending global row_index',
				S = 'queries with seen labels; seen-label overlap only',
				U = 'queries with unseen labels; unseen-label overlap only',
				H = '2*S*U/(S+U) per fold; then mean of three folds',
				gallery = 'fixed mixed gallery, excludes queries, includes training'
				)
			)
		)
	print('COMPLETE', len(all_results), flush = True)


if __name__ == '__main__': main()
