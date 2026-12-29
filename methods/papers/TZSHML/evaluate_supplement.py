"""对既有32bit码运行指南补充分析；无任何重训。"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[3];
sys.path.insert(0, str(ROOT))
from tools.experiments.depro_puxim.supplement import packed_search_benchmark
from evaluation.supplement import evaluate_supplement
from tools.data_access.fixed_splits import fixed_split
from tools.runtime.evaluate_hash import load_codes
from tools.experiments.depro_puxim.data import digest
from evaluation.metrics.hashing import evaluate_direction_v11

p = argparse.ArgumentParser();
p.add_argument('--batch', type = Path, required = True);
p.add_argument('--dataset');
a = p.parse_args()
for run in sorted(a.batch.glob('*_D32_seed2026')):
	folder = run
	run = folder / "training"
	cfg = json.loads((run / 'run.json').read_text(encoding="utf-8"))
	if cfg.get("protocol") != "v2":
		raise ValueError("请使用 v2 正式训练输出")
	ds = cfg['dataset']
	if a.dataset and ds != a.dataset: continue
	out = folder / 'evaluation' / 'supplement32.json';
	signature = {
		'codes': digest(run / 'codes.npz'), 'scorer': digest(ROOT / 'tools/experiments/depro_puxim/supplement.py')
	}
	if out.exists():
		assert json.loads(out.read_text())['signatures'] == signature
		print('REUSED supplement', run.name, flush = True);
		continue
	labels, split = fixed_split(cfg["splits"],ds,cfg["fold"])
	codes = load_codes(run/"codes.npz",split,"TZSHML")
	result = evaluate_supplement(codes,labels,split,split["excluded"],evaluate_direction_v11,"cuda:1",run/"supplement_v2")
	qi,qt,gi,gt = [codes[k] for k in ("query_image","query_text","gallery_image","gallery_text")]
	result['packed_search'] = { 'I2T': packed_search_benchmark(qi, gt), 'T2I': packed_search_benchmark(qt, gi) };
	result['signatures'] = signature
	out.write_text(json.dumps(result, indent = 2));
	print('SUPPLEMENT COMPLETE', run.name, flush = True)
