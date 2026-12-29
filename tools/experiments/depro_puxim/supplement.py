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
