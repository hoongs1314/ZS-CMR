"""指南4.2补充：固定32bit或连续表示；仅改变计分场景，不重新训练/编码。"""
import sys
from pathlib import Path as _RuntimePath

sys.path.insert(
	0, str(
		next(p for p in _RuntimePath(__file__).resolve().parents if (p / '零样本跨模态检索固定实验指导方案.md').is_file())
		)
	)
from tools.runtime.config import settings
import time
import numpy as np
from .data import digest


def supplementary(qi, qt, gi, gt, corpus, scorer, device):
	check_path = (settings()['checks']) / corpus.dataset / f'fold_{corpus.fold}.npz'
	checks = np.load(check_path)['check'];
	assert len(checks) == 1000
	assert np.isin(checks, corpus.gallery).all() and not np.isin(checks, corpus.train).any()
	ql = corpus.labels[corpus.query];
	gl = corpus.labels[corpus.gallery];
	s, u = corpus.seen, corpus.unseen
	pure_q = ql[:, u].any(1) & ~ql[:, s].any(1);
	pure_g = gl[:, u].any(1) & ~gl[:, s].any(1)
	excluded = ~np.isin(corpus.gallery, np.r_[corpus.train, checks])
	result = { 'checks_sha256': digest(check_path), 'checks_used_for_tuning': False, 'directions': { } }
	for direction, q, g in [('I2T', qi, gt), ('T2I', qt, gi)]:
		pure = scorer(q[pure_q], g[pure_g], ql[pure_q], gl[pure_g], s, u, device)[0]['pure_unseen']
		reduced = scorer(q, g[excluded], ql, gl[excluded], s, u, device)[0]
		per_class = []
		for c in u:
			selected = ql[:, c] > 0
			if not selected.any(): per_class.append(
				{ 'column': int(c), 'name': corpus.classes[c], 'queries': 0, 'metrics': None }
				);continue
			# 相关性只保留指定未见类，其他共同标签不会贡献相关性。
			m = scorer(q[selected], g, ql[selected][:, [c]], gl[:, [c]], np.array([], dtype = int), np.array([0]), device)[0][
				'unseen_semantics']
			per_class.append({ 'column': int(c), 'name': corpus.classes[c], 'queries': int(selected.sum()), 'metrics': m })
		result['directions'][direction] = {
			'pure_unseen_gallery': pure, 'exclude_train_and_checks': reduced, 'per_unseen_class': per_class
		}
	return result


def packed_search_benchmark(q, g):
	# 同一CPU实现，只测真实打包二值码的XOR/popcount与top50检索；不用评分矩阵耗时替代。
	qb = np.packbits(q > 0, axis = 1);
	gb = np.packbits(g > 0, axis = 1)
	lookup = np.array([i.bit_count() for i in range(256)], dtype = np.uint8)
	n = min(64, len(q));
	times = []

	def search(x):
		distances = lookup[np.bitwise_xor(gb, x)].sum(1)
		return np.argpartition(distances, min(49, len(gb) - 1))[:50]

	search(qb[0])
	for _ in range(3):
		start = time.perf_counter()
		for x in qb[:n]: search(x)
		times.append(time.perf_counter() - start)
	return {
		'device': 'cpu', 'bits': q.shape[1], 'queries_timed': n, 'repeats': 3, 'gallery_items': len(g),
		'gallery_packed_bytes': gb.nbytes, 'median_seconds_per_query': float(np.median(times) / n),
		'includes': 'XOR, byte lookup popcount, sum, top50 partition; arbitrary order inside distance ties; no AP scoring'
	}
