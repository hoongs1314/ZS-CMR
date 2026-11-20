import json
import os
import subprocess
from pathlib import Path

home = Path('/home/gmn')
root = home / 'codes/ZS-CMR'
extra = home / 'codes/dataset_extra/zscmr_common'
logs = home / 'logs/ZSCMR/setup_20261106'
py = str(home / 'miniconda3/envs/zscmr_torch221/bin/python')
jpy = str(home / 'miniconda3/envs/jfse_tf115/bin/python')
conda = str(home / 'miniconda3/bin/conda')
env = dict(os.environ, OPENBLAS_NUM_THREADS = '2', OMP_NUM_THREADS = '2')
results = []


def run(name, command, cwd):
	with (logs / (name + '.log')).open('w') as out:
		result = subprocess.run(command, cwd = str(cwd), env = env, stdout = out, stderr = subprocess.STDOUT)
	results.append({ 'name': name, 'exit_code': result.returncode, 'log': str(logs / (name + '.log')) })
	print(name, result.returncode, flush = True)
	if result.returncode:
		print((logs / (name + '.log')).read_text()[-2500:], flush = True)
	return result.returncode


data = home / 'datasets/processed/nuswide_clip_global'
semantic = home / 'datasets/processed/nuswide_class_semantics'
run(
	'jfse_nuswide', [
		jpy, '-B', 'run_gzsl.py', '--data', str(data), '--semantics', str(semantic),
		'--mode', 'smoke', '--batch-size', '4', '--bits', '16', '--output', 'outputs/setup_20261106_nuswide'
	], root / 'Code_JFSE'
	)
expr = "run_gzsl('%s','%s',1,16,'smoke','outputs/setup_20261106_nuswide.mat');" % (
	data / 'dataset.mat', semantic / 'class_semantics.mat'
)
run(
	'zsdh_nuswide', [conda, 'run', '--no-capture-output', '-n', 'zsdh_octave', 'octave-cli', '--quiet', '--eval', expr],
	root / 'ZSDH_ACC'
	)

for dataset in ['coco2017', 'nuswide']:
	data = home / 'datasets/processed' / (dataset + '_clip_global')
	semantics = home / 'datasets/processed' / (dataset + '_class_semantics')
	splits = home / 'datasets/processed' / (dataset + '_splits')
	for fold in range(1, 4):
		run(
			'jfse_%s_fold%d_check' % (dataset, fold), [
				jpy, '-B', 'run_gzsl.py', '--data', str(data),
				'--semantics', str(semantics), '--fold', str(fold)
			], root / 'Code_JFSE'
			)
		expr = "run_gzsl('%s','%s',%d,16,'check','');" % (data / 'dataset.mat', semantics / 'class_semantics.mat', fold)
		run(
			'zsdh_%s_fold%d_check' % (dataset, fold), [
				conda, 'run', '--no-capture-output', '-n', 'zsdh_octave',
				'octave-cli', '--quiet', '--eval', expr
			], root / 'ZSDH_ACC'
			)
		run(
			'msih_%s_fold%d_check' % (dataset, fold), [
				py, '-B', 'main_gzsl.py', '--mode', 'check',
				'--features', str(home / 'datasets/features' / (dataset + '_clip_heads')),
				'--splits', str(splits), '--fold', str(fold)
			], root / 'MSIH'
			)
	label = 'coco' if dataset == 'coco2017' else dataset
	for method, code in [
		('jfse', root / 'Code_JFSE/outputs' / ('setup_20261106_' + label) / 'codes.npz'),
		('zsdh', root / 'ZSDH_ACC/outputs' / ('setup_20261106_' + label + '.mat'))
	]:
		run(
			method + '_' + dataset + '_evaluation_smoke', [
				py, '-B', str(extra / 'evaluate_codes.py'),
				'--codes', str(code), '--splits', str(splits), '--fold', '1', '--smoke',
				'--output', str(logs / (method + '_' + dataset + '_metrics.json'))
			], extra
			)
(logs / 'validation.json').write_text(json.dumps(results, indent = 2))
assert all(r['exit_code'] == 0 for r in results), 'Some checks failed; inspect logs'
