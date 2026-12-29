from tools.runtime.config import folds_for
"""按数据集各折等权汇总，由项目评分器输出生成，不重新推算逐查询指标。"""
import argparse
import json
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser();
p.add_argument('--batch', type = Path, required = True);
a = p.parse_args()
records = [json.loads(f.read_text()) for f in sorted(a.batch.glob('*/evaluation/results.json'))]
expected = sum(len(folds_for(d)) for d in ("nuswide", "coco2017", "mirflickr")) * 4
if len(records) != expected or any(r["protocol"] != "v2" or not r["complete"] or r["seed"] != 2026 or r["method"] != "TZSHML" for r in records):
	raise ValueError("仅汇总完整的 v2 正式批次")
rows = []
for ds in ['mirflickr', 'coco2017', 'nuswide']:
	for bits in [16, 32, 64, 128]:
		group = [r for r in records if r['dataset'] == ds and r['bits'] == bits]
		assert sorted(r['fold'] for r in group) == list(folds_for(ds))
		for direction in ['I2T', 'T2I']:
			result = { 'dataset': ds, 'bits': bits, 'direction': direction, 'folds': len(folds_for(ds)), 'seed': 2026 }
			for scope in ['seen_semantics', 'unseen_semantics', 'pure_unseen', 'mixed_unseen_semantics']:
				values = [r['directions'][direction][scope]['map_all'] for r in group]
				assert all(v is not None and np.isfinite(v) for v in values)
				result[scope] = { 'mean_map_all': float(np.mean(values)), 'per_fold': values }
			rows.append(result)
(a.batch / 'summary.json').write_text(json.dumps(rows, indent = 2))
print('Verified and summarized', len(records), 'runs')
