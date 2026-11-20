"""串行运行，有错误即停止；默认仅三数据集各第1折1轮验证。"""
import argparse
import csv
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path

from data_gzsl import preflight, sha


def main():
	p = argparse.ArgumentParser()
	p.add_argument('--mode', choices = ['verify', 'full'], default = 'verify')
	p.add_argument('--epochs', type = int)
	p.add_argument('--device', default = 'cuda:0')
	p.add_argument('--features', help = '特征目录；多数据集用包含 {dataset} 的路径模板')
	p.add_argument(
		'--datasets', nargs = '+', choices = ['nuswide', 'coco2017', 'mirflickr'],
		default = ['mirflickr', 'nuswide', 'coco2017']
		)
	p.add_argument('--folds', type = int, nargs = '+', choices = [1, 2, 3]);
	p.add_argument('--plan', action = 'store_true')
	args = p.parse_args()
	if args.mode == 'full' and args.epochs is None: p.error('full 必须显式给 --epochs，避免把默认预算误认为论文设置')
	if args.features and len(args.datasets) > 1 and '{dataset}' not in args.features:
		p.error('多数据集自定义特征路径必须包含 {dataset}')
	epochs = args.epochs if args.epochs is not None else 1
	folds = args.folds if args.folds is not None else ([1] if args.mode == 'verify' else [1, 2, 3])
	assert epochs > 0 and len(set(folds)) == len(folds) and len(set(args.datasets)) == len(args.datasets)
	plan = vars(args) | dict(
		epochs = epochs, folds = folds, jobs = len(folds) * len(args.datasets), stage = 1, representation = 'continuous'
		)
	if args.plan: print(json.dumps(plan, indent = 2));return
	root = Path(__file__).resolve().parent;
	os.chdir(root)
	stamp = datetime.datetime.now().strftime('%Y%m%dT%H%M%S_%f')
	output = root / 'outputs' / f'{args.mode}_{stamp}';
	output.mkdir(parents = True, exist_ok = False)
	logs = output / 'logs';
	logs.mkdir(parents = True, exist_ok = False)
	plan.update(output = str(output), logs = str(logs))
	(output / 'plan.json').write_text(json.dumps(plan, indent = 2))
	print(json.dumps(plan), flush = True)
	locked = preflight(output / 'inputs.json', args.datasets, args.features)
	env = os.environ.copy();
	env.update(OMP_NUM_THREADS = '2', OPENBLAS_NUM_THREADS = '2', MKL_NUM_THREADS = '2', PYTHONUNBUFFERED = '1')
	records = []
	for ds in args.datasets:
		for fold in folds:
			target = output / f'{ds}_fold{fold}'
			commands = [
				[
					'train_gzsl.py', '--dataset', ds, '--fold', str(fold), '--epochs', str(epochs), '--device', args.device,
					'--output', str(target)
				],
				['evaluate_gzsl.py', '--run', str(target), '--device', args.device]
			]
			if args.features:
				commands[0] += ['--features', args.features.format(dataset = ds)]
			for stage, command in zip(['train_encode', 'evaluate'], commands):
				log = logs / f'{ds}_fold{fold}_{stage}.log'
				with log.open('w', buffering = 1) as stream:
					stream.write(json.dumps({ 'command': [sys.executable, '-u', '-B', *command] }) + '\n')
					result = subprocess.run(
						[sys.executable, '-u', '-B', *command], stdout = stream, stderr = subprocess.STDOUT, env = env
						)
					stream.write(f'EXIT_STATUS {result.returncode}\n')
				print(
					json.dumps({ 'dataset': ds, 'fold': fold, 'stage': stage, 'exit_code': result.returncode, 'log': str(log) }),
					flush = True
					)
				if result.returncode: raise RuntimeError(f'{ds} fold{fold} {stage} failed; see {log}')
			metrics = json.loads((target / 'continuous_v113/results.json').read_text());
			training = json.loads((target / 'training_report.json').read_text())
			assert metrics['complete'] and training['complete']
			assert training['train_samples'] == 5000 and training['query'] == 4000
			records.append(dict(dataset = ds, fold = fold, output = str(target), metrics = metrics, training = training))
	for entry in locked['datasets'].values():
		for filename, digest in entry['input_sha256'].items(): assert sha(filename) == digest, filename
	result = dict(
		complete = True, mode = args.mode, epochs = epochs, jobs = len(records), source_inputs_unchanged = True,
		runs = records
		)
	(output / 'results.json').write_text(json.dumps(result, indent = 2))
	with (output / 'summary.csv').open('w', newline = '') as stream:
		writer = csv.writer(stream);
		writer.writerow(
			['dataset', 'fold', 'epochs', 'representation', 'direction', 'group', 'mAP@ALL', 'P@50', 'mAP@50', 'queries']
			)
		for r in records:
			for direction, groups in r['metrics']['directions'].items():
				for group, score in groups.items():
					if group == 'harmonic': continue
					writer.writerow(
						[
							r['dataset'], r['fold'], epochs, 'continuous_cosine', direction, group, score['map_all'], score['p50'],
							score['map50'], score['queries']
						]
						)
	print(json.dumps({ 'complete': True, 'jobs': len(records), 'results': str(output / 'results.json') }), flush = True)


if __name__ == '__main__': main()
