"""统一混合图库评价；兼容 JFSE NPZ 和 ZSDH MATLAB 输出。"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'methods/papers/MSIH'))
from gzsl_metrics import evaluate_direction

p = argparse.ArgumentParser()
p.add_argument('--codes', type = Path, required = True)
p.add_argument('--splits', type = Path, required = True)
p.add_argument('--fold', type = int, choices = [1, 2, 3], required = True)
p.add_argument('--output', type = Path, required = True)
p.add_argument('--smoke', action = 'store_true')
a = p.parse_args()
assert not a.output.exists()
data = loadmat(a.codes) if a.codes.suffix == '.mat' else np.load(a.codes)
fold = np.load(a.splits / ('fold_%d.npz' % a.fold))
labels = np.load(a.splits / 'labels_task.npy')
q = np.asarray(data['query_rows']).reshape(-1).astype(np.int64)
g = np.asarray(data['gallery_rows']).reshape(-1).astype(np.int64)
assert len(np.unique(q)) == len(q) and len(np.unique(g)) == len(g)
assert np.isin(q, fold['query']).all() and np.isin(g, fold['gallery']).all()
if not a.smoke:
	assert np.array_equal(np.sort(q), np.sort(fold['query']))
	assert np.array_equal(np.sort(g), np.sort(fold['gallery']))
order = np.argsort(g)
g = g[order]
out = {
	'fold': a.fold, 'query_count': len(q), 'gallery_count': len(g), 'smoke': a.smoke,
	'metric': 'MAP@50; AP denominator=min(all relevant gallery items,50); zero relevance=0',
	'ranking': 'one shared mixed gallery; Hamming ties ordered by global row_index',
	'mixed_queries': 'included in both seen and unseen semantic reports',
	'code_file': str(a.codes)
}
for representation in ['codes', 'embeddings']:
	if 'query_image_' + representation not in data:
		continue
	arrays = { }
	for subset, n in [('query', len(q)), ('gallery', len(g))]:
		for mod in ['image', 'text']:
			key = subset + '_' + mod
			v = np.asarray(data[key + '_' + representation], dtype = np.float32)
			assert v.ndim == 2 and v.shape[0] == n and np.isfinite(v).all()
			if representation == 'codes':
				assert np.isin(v, [-1, 1]).all()
			else:
				v = v / np.maximum(np.linalg.norm(v, axis = 1, keepdims = True), 1e-12)
			arrays[key] = v[order] if subset == 'gallery' else v
	scores = { }
	for source, target in [('image', 'text'), ('text', 'image')]:
		scores[source + '_to_' + target] = evaluate_direction(
			arrays['query_' + source], arrays['gallery_' + target],
			labels[q], labels[g], fold['seen_columns'], fold['unseen_columns'], topk = 50
			)
	out['hamming' if representation == 'codes' else 'continuous_cosine'] = scores
a.output.write_text(json.dumps(out, indent = 2))
print(json.dumps({ 'validated': True, 'query': len(q), 'gallery': len(g), 'smoke': a.smoke, 'output': str(a.output) }))
