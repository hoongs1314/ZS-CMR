"""JFSE阶段1三数据集全折编排：默认显示计划，--launch 执行连续训练与评价。"""
import sys
from pathlib import Path as _RuntimePath

sys.path.insert(
	0, str(
		next(p for p in _RuntimePath(__file__).resolve().parents if (p / '零样本跨模态检索固定实验指导方案.md').is_file())
		)
	)
from tools.runtime.config import settings
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]


def main():
	p = argparse.ArgumentParser(description = __doc__)
	p.add_argument('--launch', action = 'store_true');
	p.add_argument('--plan', action = 'store_true')
	p.add_argument('--output', type = Path)
	p.add_argument('--epochs', type = int, default = 500);
	p.add_argument('--batch-size', type = int, default = 64)
	p.add_argument('--seed', type = int, default = 2026);
	p.add_argument('--unseen-batch-size', type = int, default = 0)
	for name, value in [('beta-da', .0001), ('gamma-adv', .01), ('lambda-cyc', .1)]: p.add_argument(
		'--' + name, type = float, default = value
		)
	p.add_argument(
		'--datasets', nargs = '+', choices = ['mirflickr', 'coco2017', 'nuswide'],
		default = ['mirflickr', 'coco2017', 'nuswide']
		)
	p.add_argument('--folds', nargs = '+', type = int, choices=(1,2,3,4), default=None)
	p.add_argument('--train-python', default = os.environ.get('ZS_CMR_TRAIN_PYTHON', sys.executable))
	p.add_argument('--eval-python', default = os.environ.get('ZS_CMR_EVAL_PYTHON', sys.executable))
	a = p.parse_args()

	stamp = datetime.datetime.now().strftime('%Y%m%dT%H%M%S')
	output = a.output or Path(__file__).parent / 'outputs' / ('continuous_' + stamp)
	jobs = []
	for ds in a.datasets:
		from tools.runtime.config import folds_for,split_dir
		for fold in folds_for(ds,a.folds):
			out = output / f'{ds}_fold{fold}';
			base = (settings()['processed'])
			train = [
				a.train_python, '-u', '-B', str(Path(__file__).with_name('run_gzsl.py')), '--mode', 'train',
				'--device', settings()['device'].replace('cuda:', 'gpu:'), '--data', str(base / (ds + '_clip_global_v2')),
				'--semantics', str(base / (ds + '_class_semantics_v2')), '--fold', str(fold), '--output', str(out)
			]
			for key in ['epochs', 'batch_size', 'seed', 'unseen_batch_size', 'beta_da', 'gamma_adv', 'lambda_cyc']:
				train += ['--' + key.replace('_', '-'), str(getattr(a, key))]
			evaluate = [
				a.eval_python, '-u', '-B', '-m', 'evaluation.evaluate_features', '--source', str(out / 'embeddings.npz'),
				'--splits', str(split_dir(ds)), '--dataset', ds, '--fold', str(fold), '--method', 'JFSE',
				'--seed', str(a.seed), '--device', settings()['device'], '--output', str(out / 'continuous_v113')
			]
			jobs.append(dict(dataset = ds, fold = fold, train = train, evaluate = evaluate))
	print(json.dumps(jobs, ensure_ascii = False, indent = 2), flush = True)
	if not a.launch: return
	output.mkdir(parents = True, exist_ok = False)
	(output / 'commands.json').write_text(json.dumps(jobs, indent = 2), encoding = 'utf-8')
	env = dict(os.environ, OMP_NUM_THREADS = '2', OPENBLAS_NUM_THREADS = '2', MKL_NUM_THREADS = '2')
	for job in jobs:
		for stage in ['train', 'evaluate']:
			with (output / f"{job['dataset']}_fold{job['fold']}_{stage}.log").open('x') as log:
				subprocess.run(job[stage], cwd = ROOT, env = env, stdout = log, stderr = subprocess.STDOUT, check = True)
	print('COMPLETE', len(jobs), output, flush = True)


if __name__ == '__main__': main()
