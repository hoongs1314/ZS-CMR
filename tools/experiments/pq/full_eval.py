"""完整16/32/64/128 bit评价：按码长升序执行，可选复用已有32位结果。"""
import argparse
from tools.runtime.config import folds_for,split_dir
from tools.data_access.fixed_splits import fixed_split
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from evaluation.api import ROOT, sha, write_json
from .summarize import summarize

BITS = [16, 32, 64, 128]
DATASETS = ['mirflickr', 'coco2017', 'nuswide']


TOTAL_FOLDS = sum(len(folds_for(d)) for d in DATASETS)
TOTAL_RUNS = TOTAL_FOLDS * len(BITS)


def check_batch(batch, bits):
	expected = { (d, f) for d in DATASETS for f in folds_for(d) }
	keys = [(r['dataset'], r['fold']) for r in batch['runs']]
	assert batch['complete'] and batch['expected'] == len(keys) == len(expected) and set(keys) == expected
	for r in batch['runs']:
		assert r['complete'] and r['method'] == 'PuXIM-ML' and r['encoder'] == 'itq_rotation_pq'
		assert r['bits'] == r['itq_dimension'] == bits and r['subspaces'] == bits // 8 and r['centroids'] == 256
		split = fixed_split(split_dir(r['dataset']),r['dataset'],r['fold'])[1]
		assert r['protocol']=='v2' and r['fit_pairs'] == len(split['train']) and r['fit_vectors'] == 2*len(split['train']) and r['seed'] == 2026 and r['fit_iterations'] == 50
		assert r['retrain_network'] is False and r['refit_itq'] is False


def verify_reuse(folder):
	batch = json.loads((folder / 'results.json').read_text())
	check_batch(batch, 32)
	signatures = { }
	for r in batch['runs']:
		sub = folder / f"PuXIM-ML_{r['dataset']}_fold{r['fold']}_itq32d_pq32bit"
		for name, field in [('codebook.npz', 'codebook_sha256'), ('gallery_codes.npz', 'codes_sha256')]:
			assert sha(sub / name) == r[field], sub / name
		for direction in ['I2T', 'T2I']:
			with np.load(sub / f'{direction}_per_query.npz') as z:
				assert all(z[k].shape == (len(fixed_split(split_dir(r['dataset']),r['dataset'],r['fold'])[1]['query']), 4) and np.isfinite(z[k]).all() for k in ['seen', 'unseen', 'any'])
		for f, h in r['input_sha256'].items():
			if f in signatures: assert signatures[f] == h
			signatures[f] = h
	# 检查旧特征、固定划分、ITQ参数及评分器仍为当时版本，避免混入异条件结果。
	for f, h in signatures.items(): assert sha(f) == h, f'复用来源改变: {f}'
	return batch


def main():
	p = argparse.ArgumentParser(description = __doc__)
	p.add_argument('--itq-root', type = Path, required = True)
	p.add_argument('--reuse32', type = Path)
	p.add_argument('--output', type = Path, required = True)
	p.add_argument('--device', default = 'cuda:0')
	a = p.parse_args()
	reused = verify_reuse(a.reuse32) if a.reuse32 else None
	reused_runs = len(reused['runs']) if reused else 0
	a.output.mkdir(parents = True, exist_ok = False)
	version = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd = ROOT, text = True).strip()
	write_json(
		a.output / 'config.json', dict(
			bits = BITS, datasets = DATASETS, folds = {d:folds_for(d) for d in DATASETS},
			itq_root = str(a.itq_root), reuse32 = str(a.reuse32) if reused else None, seed = 2026, iterations = 50,
			shared_codebook = True, centroids = 256, subspaces = 'bits/8', itq_dimension = 'bits',
			query = 'unquantized ITQ projection', distance = 'float64 squared-L2 ADC, exhaustive',
			protocol = 'v2 with user-authorized PQ ADC extension',
			guide_sha256 = sha(ROOT / '零样本跨模态检索固定实验指导方案.md'),
			git_commit = version, device = a.device, expected = TOTAL_RUNS, new_runs = TOTAL_RUNS - reused_runs, reused_runs = reused_runs
			)
		)
	batches = {32: (a.reuse32, reused)} if reused else {}
	write_json(a.output / 'results.json', dict(complete = False, expected = TOTAL_RUNS, completed = reused_runs, runs = reused['runs'] if reused else []))
	for bits in BITS:
		if bits in batches:
			continue
		out = a.output / f'{bits}bit'
		command = [
			sys.executable, '-B', '-u', '-m', 'tools.experiments.pq.run', '--itq-root', str(a.itq_root),
			'--output', str(out), '--datasets', *DATASETS, '--itq-dimension', str(bits),
			'--subspaces', str(bits // 8), '--iterations', '50', '--seed', '2026', '--device', a.device
		]
		print('START_BITS', bits, flush = True)
		subprocess.run(command, cwd = ROOT, check = True)
		batch = json.loads((out / 'results.json').read_text());
		check_batch(batch, bits)
		summarize(out);
		batches[bits] = (out, batch)
		runs = [r for b in sorted(batches) for r in batches[b][1]['runs']]
		write_json(a.output / 'results.json', dict(complete = False, expected = TOTAL_RUNS, completed = len(runs), runs = runs))
	records = [];
	run_paths = []
	for bits in BITS:
		folder, batch = batches[bits]
		comparison = json.loads((folder / 'comparison.json').read_text())
		assert comparison['complete'] and comparison['runs'] == TOTAL_FOLDS
		records.extend(dict(m, comparison_bits = bits) for m in comparison['means'])
		run_paths.extend(
			dict(
				dataset = r['dataset'], fold = r['fold'], bits = bits,
				directory = str(folder / f"PuXIM-ML_{r['dataset']}_fold{r['fold']}_itq{bits}d_pq{bits}bit"),
				reused = reused is not None and bits == 32
				) for r in batch['runs']
			)
	write_json(
		a.output / 'comparison.json', dict(
			complete = True, expected = TOTAL_RUNS, runs = TOTAL_RUNS, reused_runs = reused_runs, new_runs = TOTAL_RUNS - reused_runs,
			means = records, run_paths = run_paths, git_commit = version
			)
		)
	write_json(
		a.output / 'results.json', dict(
			complete = True, expected = TOTAL_RUNS, completed = TOTAL_RUNS,
			runs = [r for b in BITS for r in batches[b][1]['runs']]
			)
		)
	print(f'COMPLETE_ALL_BITS {TOTAL_RUNS} runs; reused {reused_runs}; new {TOTAL_RUNS - reused_runs}', flush = True)


if __name__ == '__main__': main()
