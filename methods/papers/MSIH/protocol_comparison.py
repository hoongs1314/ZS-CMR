"""固定已训练哈希码；R1/R2/R3 分域对照与统一库三场景评价。"""
import sys
from pathlib import Path as _RuntimePath

sys.path.insert(
	0, str(
		next(p for p in _RuntimePath(__file__).resolve().parents if (p / '零样本跨模态检索固定实验指导方案.md').is_file())
		)
	)
from tools.runtime.config import settings
import csv, json, time, hashlib
from pathlib import Path
import numpy as np
import torch

ROOT = (settings()['root'] / 'methods/papers/MSIH')
OUT = ROOT / 'runs/protocol_comparison_20261106'
OLD = ROOT / 'runs/full_retrieval_20261106'
DS = ('nuswide', 'coco2017', 'mirflickr');
BITS = (8, 16, 32, 64, 128)


def sha(p):
	h = hashlib.sha256()
	with Path(p).open('rb') as f:
		for b in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(b)
	return h.hexdigest()


def dump(p, v):
	tmp = p.with_suffix('.tmp');
	tmp.write_text(json.dumps(v, ensure_ascii = False, indent = 2));
	tmp.replace(p)


def aps(hit, total):
	h = hit.astype(np.float64);
	n = h.sum(1);
	num = (h.cumsum(1) / np.arange(1, 51) * h).sum(1)
	return num / np.maximum(n, 1), num / np.maximum(np.minimum(total, 50), 1)


def evaluate(q, g, ql, gl, s, u, device, check_cpu):
	qs = ql[:, s].any(1);
	qu = ql[:, u].any(1);
	gs = gl[:, s].any(1);
	gu = gl[:, u].any(1)
	masks = { 'pure_seen': qs & ~qu, 'pure_unseen': qu & ~qs, 'mixed': qs & qu }
	assert min((gs & ~gu).sum(), (gu & ~gs).sum()) >= 50
	qt = torch.tensor(q, dtype = torch.float32, device = device);
	gt = torch.tensor(g, dtype = torch.float32, device = device)
	gly = torch.tensor(gl, dtype = torch.float32, device = device);
	qly = torch.tensor(ql, dtype = torch.float32, device = device)
	gut = torch.tensor(gu, device = device);
	gst = torch.tensor(gs, device = device)
	order = torch.arange(len(g), 0, -1, device = device, dtype = torch.int64)
	ranks = { k: [] for k in ['unified', 'domain', 'strict'] };
	totals = { 'all': [], 'unseen': [] }
	for a in range(0, len(q), 64):
		key = (qt[a:a + 64] @ gt.T).to(torch.int64) * (len(g) + 1) + order
		uq = torch.tensor(qu[a:a + 64], device = device)[:, None]
		allow_dom = uq == gut[None, :]
		allow_strict = torch.where(uq, (gut & ~gst)[None, :], (gst & ~gut)[None, :])
		ranks['unified'].append(key.topk(50, dim = 1, sorted = True).indices.cpu().numpy())
		for name, allow in [('domain', allow_dom), ('strict', allow_strict)]: ranks[name].append(
			key.masked_fill(~allow, torch.iinfo(torch.int64).min).topk(50, dim = 1, sorted = True).indices.cpu().numpy()
			)
		totals['all'].append(((qly[a:a + 64] @ gly.T) > 0).sum(1).cpu().numpy())
		totals['unseen'].append(((qly[a:a + 64, u] @ gly[:, u].T) > 0).sum(1).cpu().numpy())
	ranks = { k: np.concatenate(v) for k, v in ranks.items() };
	totals = { k: np.concatenate(v) for k, v in totals.items() }
	cpu_checks = 0
	if check_cpu:
		for mask in masks.values():
			i = int(np.flatnonzero(mask)[0]);
			score = g.astype(np.float32) @ q[i].astype(np.float32)
			for name, allowed in [
				('unified', np.ones(len(g), bool)), ('domain', gu == qu[i]), ('strict', gu & ~gs if qu[i] else gs & ~gu)
			]:
				ix = np.flatnonzero(allowed);
				ref = ix[np.argsort(-score[ix], kind = 'stable')[:50]]
				assert np.array_equal(ref, ranks[name][i]), (name, i);
				cpu_checks += 1
	values = { }
	for name, rank in ranks.items():
		chosen = gl[rank].astype(bool)
		for scope, cols in [('all', np.arange(gl.shape[1])), ('unseen', u)]:
			hit = (chosen[:, :, cols] & ql[:, None, cols].astype(bool)).any(2)
			values[name + '_' + scope] = aps(hit, totals[scope])
	# 三方案Closed相同；严格域的混合查询不参与统计。
	repro = []
	for scheme in ['R1', 'R2', 'R3']:
		for domain in ['closed', 'open']:
			mask = masks['pure_seen'] if domain == 'closed' else (masks['pure_unseen'] if scheme == 'R1' else qu)
			gallery = 'strict' if scheme == 'R1' else 'domain';
			scope = 'unseen' if scheme == 'R3' and domain == 'open' else 'all'
			v = values[gallery + '_' + scope][0][mask]
			gmask = (gs & ~gu) if domain == 'closed' else ((gu & ~gs) if scheme == 'R1' else gu)
			repro.append(
				dict(
					scheme = scheme, domain = domain, queries = int(mask.sum()), gallery = int(gmask.sum()),
					map = float(v.mean()), no_hits = int((v == 0).sum())
					)
				)
	research = []
	for scenario in ['pure_seen', 'pure_unseen', 'mixed', 'mixed_unseen']:
		mask = masks['mixed'] if scenario == 'mixed_unseen' else masks[scenario];
		scope = 'unseen' if scenario == 'mixed_unseen' else 'all'
		author, capped = values['unified_' + scope];
		total = totals[scope][mask];
		assert (total > 0).all()
		research.append(
			dict(
				scenario = scenario, queries = int(mask.sum()), gallery = len(g), map = float(capped[mask].mean()),
				author_map = float(author[mask].mean()), no_hits = int((capped[mask] == 0).sum()),
				zero_positive = int((total == 0).sum())
				)
			)
	# 少量真实查询独立按显式循环复核AP分子和分母。
	for scenario in ['pure_seen', 'pure_unseen', 'mixed', 'mixed_unseen']:
		mask = masks['mixed'] if scenario == 'mixed_unseen' else masks[scenario];
		scope = 'unseen' if scenario == 'mixed_unseen' else 'all';
		cols = u if scope == 'unseen' else np.arange(gl.shape[1]);
		i = int(np.flatnonzero(mask)[0]);
		rank = ranks['unified'][i]
		hit = [bool(np.any(ql[i, cols] & gl[j, cols])) for j in rank];
		n = 0;
		num = 0.
		for j, h in enumerate(hit, 1):
			if h: n += 1;num += n / j
		total = int(np.any(gl[:, cols] & ql[i, cols], axis = 1).sum())
		assert abs(num / max(1, min(50, total)) - values['unified_' + scope][1][i]) < 1e-12
	return repro, research, ranks, values, cpu_checks


def main():
	"""阻止旧实验诊断直接使用历史索引"""
	raise SystemExit("仅留存旧协议实现。v2 正式码请使用 python -m tools.runtime.evaluate_hash")


def _historical_main():
	torch.set_num_threads(4);
	torch.backends.cuda.matmul.allow_tf32 = False;
	torch.backends.cudnn.allow_tf32 = False
	device = 'cuda:0';
	torch.cuda.set_per_process_memory_fraction(0.20, 0);
	assert torch.cuda.device_count() == 2 and all('4090' in torch.cuda.get_device_name(i) for i in [0, 1])
	OUT.mkdir(exist_ok = True);
	source = sha(__file__);
	rr = [];
	ee = [];
	allhash = { };
	cpu_checks = 0;
	regression = 0;
	jobs = 0
	for ds in DS:
		sd = (settings()['processed']) / (ds + '_splits');
		labels = np.load(sd / 'labels_task.npy') > 0
		for fold in [1, 2, 3]:
			sp = dict(np.load(sd / f'fold_{fold}.npz'));
			s = sp['seen_columns'];
			u = sp['unseen_columns'];
			qr = np.sort(sp['query']);
			gr = np.sort(sp['gallery']);
			ql = labels[qr];
			gl = labels[gr]
			assert not labels[sp['train']][:, u].any();
			assert not np.intersect1d(qr, gr).size
			for bit in BITS:
				name = f'{ds}_fold{fold}_{bit}bit';
				run = ROOT / 'runs/full_experiment' / name
				tracked = [run / x for x in ['hash_codes.npz', 'last.pt', 'metrics.json', 'run.json']] + [
					sd / 'labels_task.npy', sd / f'fold_{fold}.npz'
				]
				hashes = { str(p): sha(p) for p in tracked };
				allhash.update(hashes)
				z = dict(np.load(run / 'hash_codes.npz'));
				assert np.array_equal(qr, z['query_rows']) and np.array_equal(gr, z['gallery_rows'])
				old = json.loads((OLD / f'{ds}_fold{fold}_MSIH_{bit}.json').read_text());
				assert old['hash_codes_sha256'] == hashes[str(run / 'hash_codes.npz')]
				result = dict(dataset = ds, fold = fold, bits = bit, source_sha256 = source, inputs = hashes, directions = { })
				start = time.time()
				for direction, qm, gm in [('I2T', 'image', 'text'), ('T2I', 'text', 'image')]:
					q = z['query_' + qm];
					g = z['gallery_' + gm];
					assert np.isin(q, [-1, 1]).all() and np.isin(g, [-1, 1]).all()
					r, e, ranks, values, n = evaluate(q, g, ql, gl, s, u, device, bit in [8, 128]);
					cpu_checks += n
					cached = np.load(OLD / f'{ds}_fold{fold}_MSIH_{bit}_{direction}_ranks.npz')
					for k in ['unified', 'domain']: assert np.array_equal(ranks[k], cached[k + '_rank'])
					for k in ['all', 'unseen']: assert np.allclose(
						np.column_stack(values['unified_' + k]), cached['unified_' + k][:, :2], atol = 1e-12, rtol = 0
						)
					for row in e:
						group = 'mixed' if row['scenario'] == 'mixed_unseen' else row['scenario'];
						scope = 'unseen' if row['scenario'] == 'mixed_unseen' else 'all'
						ref = next(
							x for x in old['directions'][direction]['metrics'] if
							(x['gallery'], x['query_group'], x['relevance']) == ('unified', group, scope)
							)
						assert abs(row['map'] - ref['ap_capped']) < 1e-10;
						regression += 1
					result['directions'][direction] = dict(reproduction = r, research = e)
					np.savez_compressed(
						OUT / (name + '_' + direction + '.npz'), **{ k + '_rank': v.astype(np.int32) for k, v in ranks.items() },
						**{ k: np.column_stack(v) for k, v in values.items() if k.startswith('unified_') },
						**{ k + '_author': v[0] for k, v in values.items() if not k.startswith('unified_') }
						)
					ident = dict(dataset = ds, fold = fold, bits = bit, direction = direction)
					rr.extend([{ **ident, **x } for x in r]);
					ee.extend([{ **ident, **x } for x in e])
				dump(OUT / (name + '.json'), result);
				jobs += 1;
				print(f'{jobs}/45 {name} {time.time() - start:.1f}s', flush = True)
	for path, h in allhash.items(): assert sha(path) == h, ('input modified', path)
	for name, rows in [('reproduction', rr), ('research', ee)]:
		with (OUT / (name + '.csv')).open('w', newline = '') as f:
			w = csv.DictWriter(f, fieldnames = list(rows[0]));
			w.writeheader();
			w.writerows(rows)
	dump(
		OUT / 'verification.json', dict(
			status = 'complete', jobs = jobs, directional_jobs = 90, cpu_rank_checks = cpu_checks,
			research_regression_checks = regression, source_sha256 = source, gpu = torch.cuda.get_device_name(0),
			device = device, torch = torch.__version__, inputs_unchanged = allhash,
			csv_sha256 = { n: sha(OUT / n) for n in ['reproduction.csv', 'research.csv'] }
			)
		)
	dump(
		OUT / 'protocol.json', dict(
			training = 'unchanged', splits = 'existing fold indices unchanged; NUS and COCO alphabetical; MIR fixed balanced',
			queries = 'original queries retained; R1 removes mixed queries',
			R1 = 'pure-seen -> pure-seen / pure-unseen -> pure-unseen; all stored task labels',
			R2 = 'pure-seen -> pure-seen / any-unseen -> any-unseen; all labels',
			R3 = 'same as R2; open relevance uses unseen columns only',
			reproduction_ap = 'sum precision at top50 hits / top50 hit count; no hits=0',
			research_ap = 'sum precision at top50 hits / min(50,total relevant in full gallery); no hits=0',
			research = 'pure_seen,pure_unseen,mixed; all labels; mixed_unseen diagnostic on same mixed ranks',
			ties = 'ascending original global row', fold_aggregation = 'equal mean of three folds',
			checkpoint = 'existing saved final hash codes; no checkpoint selection'
			)
		)
	print('ALL COMPLETE', flush = True)


if __name__ == '__main__': main()
