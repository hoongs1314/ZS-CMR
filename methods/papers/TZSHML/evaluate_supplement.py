"""对既有32bit码运行指南补充分析；无任何重训。"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[3];
sys.path.insert(0, str(ROOT))
from tools.experiments.depro_puxim.supplement import supplementary, packed_search_benchmark
from tools.experiments.depro_puxim.data import digest
from evaluation.metrics.hashing import evaluate_direction_v11

p = argparse.ArgumentParser();
p.add_argument('--batch', type = Path, required = True);
p.add_argument('--dataset');
a = p.parse_args()
for run in sorted(a.batch.glob('*_D32_seed2024')):
	cfg = json.loads((run / 'run.json').read_text());
	ds = cfg['dataset'].replace('_splits', '')
	if a.dataset and ds != a.dataset: continue
	out = run / 'evaluation_v112' / 'supplement32.json';
	signature = {
		'codes': digest(run / 'codes.npz'), 'scorer': digest(ROOT / 'tools/experiments/depro_puxim/supplement.py')
	}
	if out.exists():
		assert json.loads(out.read_text())['signatures'] == signature
		print('REUSED supplement', run.name, flush = True);
		continue
	base = Path(cfg['splits']);
	split = dict(np.load(base / f"fold_{cfg['fold']}.npz"));
	labels = np.load(base / 'labels_task.npy')
	c = SimpleNamespace(
		dataset = ds, fold = cfg['fold'], train = split['train'], query = split['query'], gallery = split['gallery'],
		seen = split['seen_columns'], unseen = split['unseen_columns'], labels = labels,
		classes = [x['name'] for x in json.loads((base / 'classes.json').read_text())['columns']]
		)
	z = np.load(run / 'codes.npz');
	codes = [(2 * z[k].astype(np.int8) - 1) for k in ['query_image', 'query_text', 'gallery_image', 'gallery_text']]
	result = supplementary(*codes, c, evaluate_direction_v11, 'cuda:1');
	qi, qt, gi, gt = codes
	result['packed_search'] = { 'I2T': packed_search_benchmark(qi, gt), 'T2I': packed_search_benchmark(qt, gi) };
	result['signatures'] = signature
	out.write_text(json.dumps(result, indent = 2));
	print('SUPPLEMENT COMPLETE', run.name, flush = True)
