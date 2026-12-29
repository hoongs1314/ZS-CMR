"""核验已训练模型后串行重评连续特征；从不读取历史指标作为新结果。"""
import sys
from pathlib import Path as _RuntimePath

sys.path.insert(
	0, str(
		next(p for p in _RuntimePath(__file__).resolve().parents if (p / '零样本跨模态检索固定实验指导方案.md').is_file())
		)
	)
from tools.runtime.config import settings,folds_for
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from evaluation.api import ROOT, DATASETS, sha, write_json, fixed_split, load_features, evaluate_run

METHODS = ['JFSE', 'MDVAE', 'DePro-ML', 'PuXIM-ML']
GROUPS = ['seen_semantics', 'unseen_semantics', 'pure_unseen', 'mixed_unseen_semantics']


def audit(root, data_root, method, dataset, fold):
	"""仅按 v2 训练入口的签名定位对应连续输出"""
	from tools.runtime.config import split_dir, MANIFEST_ID
	name = method.removesuffix("-ML")
	candidates = []
	for record in root.rglob("launch.json"):
		run = json.loads(record.read_text(encoding="utf8"))
		if (run.get("manifest_id")==MANIFEST_ID and run["status"]=="commands_completed"
				and (run["method"],run["dataset"],run["fold"])==(name,dataset,fold)):
			candidates.append((record,run))
	if len(candidates)!=1:
		raise ValueError(f"{method} {dataset} fold {fold} 需唯一匹配的 v2 训练输出，请缩小来源目录")
	record,run = candidates[0]
	folder = record.parent/"training"
	source = folder if method.endswith("-ML") else folder/"embeddings.npz"
	ref = folder/"continuous/results.json" if source==folder else record.parent/"evaluation/results.json"
	saved = json.loads(ref.read_text(encoding="utf8"))
	if not saved["complete"] or saved["protocol"]!="v2" or saved["method"]!=method:
		raise ValueError("连续结果身份不匹配")
	splits = split_dir(dataset)
	_,split = fixed_split(splits,dataset,fold)
	features, files = load_features(source,split)
	for file in files+[splits/f"fold_{fold}.npz"]:
		if saved["input_sha256"].get(str(file))!=sha(file):
			raise ValueError(f"输入签名不符 {file}")
	return dict(method=method,dataset=dataset,fold=fold,seed=run["seed"],source=str(source),
	            splits=str(splits),feature_dimension=features["query_image"].shape[1],
	            training_sha256={str(f):sha(f) for f in [record,ref]},
	            feature_sha256={str(f):sha(f) for f in files})


def summarize(output, results, expected):
	rows = []
	for result in results:
		for direction in ['I2T', 'T2I']:
			for group in GROUPS:
				m = result['directions'][direction][group]
				rows.append(
					[result['method'], result['dataset'], result['fold'], direction, group, m['map_all'], m['p50'], m['map50']]
					)
	means = []
	for method in dict.fromkeys(r['method'] for r in results):
		for dataset in DATASETS:
			chosen = [r for r in results if r['method'] == method and r['dataset'] == dataset]
			if { r['fold'] for r in chosen } != set(folds_for(dataset)): continue
			for direction in ['I2T', 'T2I']:
				for group in GROUPS:
					scores = [r['directions'][direction][group] for r in chosen]
					values = [None if any(s[k] is None for s in scores) else float(np.mean([s[k] for s in scores])) for k in
										['map_all', 'p50', 'map50']]
					means.append([method, dataset, 'mean_all_folds', direction, group, *values])
	with (output / 'summary.csv').open('w', encoding = 'utf-8-sig', newline = '') as f:
		w = csv.writer(f);
		w.writerow(['method', 'dataset', 'fold', 'direction', 'group', 'mAP@ALL', 'P@50', 'mAP@50']);
		w.writerows(rows + means)
	write_json(
		output / 'results.json', dict(
			complete = len(results) == expected, completed = len(results), expected = expected, stage = 1, runs = results
			)
		)


def main():
	p = argparse.ArgumentParser(description = __doc__)
	p.add_argument('--source-root', type = Path, default = ROOT);
	p.add_argument('--data-root', type = Path, default = (settings()['processed']))
	p.add_argument('--output', type = Path, required = True);
	p.add_argument('--audit-only', action = 'store_true')
	p.add_argument('--methods', choices = METHODS, nargs = '+', default = METHODS)
	p.add_argument('--datasets', choices = DATASETS, nargs = '+', default = list(DATASETS));
	p.add_argument('--folds', choices = [1, 2, 3,4], type = int, nargs = '+', default=None)
	a = p.parse_args();
	a.output.mkdir(parents = True, exist_ok = False);
	jobs = []
	for dataset in a.datasets:
		for method in a.methods:
			for fold in folds_for(dataset,a.folds):
				job = audit(a.source_root, a.data_root, method, dataset, fold);
				jobs.append(job)
				print('AUDITED', method, dataset, fold, flush = True)
	write_json(
		a.output / 'manifest.json',
		dict(complete = True, jobs = jobs, protocol = 'v2', scoring = 'fresh continuous features only')
		)
	if a.audit_only: return
	results = []
	for job in jobs:
		# 审核与使用之间再次核对，避免串行等待时来源被其他任务替换。
		assert all(sha(path) == digest for path, digest in (job['training_sha256'] | job['feature_sha256']).items())
		out = a.output / (job['method'] + '_' + job['dataset'] + '_fold' + str(job['fold']))
		result = evaluate_run(
			job['source'], job['splits'], job['dataset'], job['fold'], job['method'], out, seed=job["seed"], provenance = job
			)
		results.append(result);
		summarize(a.output, results, len(jobs))
	print('COMPLETE', len(results), a.output, flush = True)


if __name__ == '__main__': main()
