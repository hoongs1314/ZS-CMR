"""复用阶段1特征和ITQ参数，独立拟合共享PQ并对完整库进行ADC检索。"""
import argparse
from tools.runtime.config import folds_for
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from evaluation.api import ROOT, sha, write_json, fixed_split, load_features, positions
from tools.quantization import ProductQuantizer
from tools.quantization.itq_adapter import ITQProjection
from .evaluate import evaluate_adc


def run_one(folder, args):
	oldfile = folder / 'results.json'
	old = json.loads(oldfile.read_text())
	assert old['protocol']=='v2' and old['complete'] and old['method'] == args.method and old['encoder'] == 'itq'
	job = old['stage1_provenance']
	labels, split = fixed_split(job['splits'], old['dataset'], old['fold'])
	features, files = load_features(old['source'], split)
	files += [
		Path(job['splits']) / f"fold_{old['fold']}.npz", Path(job['splits']) / 'labels_task.npy',
		Path(job['splits']) / 'classes.json'
	]
	for f in files:
		assert sha(f) == old['input_sha256'][str(f)], f'ITQ输入发生变化: {f}'
	encoder = folder / 'encoder.npz'
	assert sha(encoder) == old['parameters_sha256']
	assert np.array_equal(np.load(folder / 'fit_rows.npy'), split['train'])
	guide = ROOT / '零样本跨模态检索固定实验指导方案.md'
	stage1file = Path(job['continuous_result'])
	stage1 = json.loads(stage1file.read_text())
	for f in files: assert stage1['input_sha256'][str(f)] == sha(f)
	assert stage1['complete'] and stage1['fold'] == old['fold'] and stage1['dataset'] == old['dataset']
	bound_files = files + [encoder, folder / 'fit_rows.npy', oldfile, stage1file, guide]
	bound_files += list(Path(__file__).parent.glob('*.py')) + list((ROOT / 'tools/quantization').glob('*.py'))
	bound_files += [
		ROOT / 'evaluation/evaluate_features.py', ROOT / 'evaluation/metrics/continuous.py',
		ROOT / 'evaluation/metrics/hashing.py'
	]
	signatures = { str(f): sha(f) for f in bound_files }
	if shutil.disk_usage(args.output).free < 2 * 1024 ** 3: raise RuntimeError('剩余磁盘不足2 GiB，暂停新增输出')
	out = args.output / f"{old['method']}_{old['dataset']}_fold{old['fold']}_itq{old['bits']}d_pq{args.subspaces * 8}bit"
	out.mkdir(exist_ok = False)
	projection = ITQProjection(encoder)
	projected = { k: projection.transform(v) for k, v in features.items() }
	del features
	# 用既有二值码核对适配器确实重现同一ITQ的sign之前表示。
	with np.load(folder / 'codes_packed.npz') as z:
		for key, v in projected.items():
			assert np.array_equal(np.packbits(v >= 0, axis = 1, bitorder = 'little'), z[key]), key
	train = np.concatenate([projected["train_image"], projected["train_text"]])
	started = time.perf_counter()
	pq = ProductQuantizer(args.subspaces, 256, args.iterations, args.seed).fit(train)
	fit_seconds = time.perf_counter() - started
	pq.save(out / 'codebook.npz')
	restored = ProductQuantizer.load(out / 'codebook.npz')
	codes = { mod: restored.encode(projected['gallery_' + mod]) for mod in ['image', 'text'] }
	for mod in codes: assert np.array_equal(codes[mod][:17], pq.encode(projected['gallery_' + mod][:17]))
	np.savez(out / 'gallery_codes.npz', gallery_rows = split['gallery'], **codes)
	np.savez(
		out / 'query_vectors.npz', query_rows = split['query'], image = projected['query_image'],
		text = projected['query_text']
		)
	np.save(out / 'fit_rows.npy', split['train'])
	result = dict(
		method = old['method'], dataset = old['dataset'], fold = old['fold'], seed = args.seed, complete = False,
		encoder = 'itq_rotation_pq', itq_dimension = old['bits'], bits = pq.code_bits, subspaces = args.subspaces,
		centroids = 256,
		fit_pairs = len(split['train']), fit_vectors = len(train), fit_iterations = args.iterations,
		fit_seconds = fit_seconds,
		fit_history = pq.history, shared_modal_mapping = True, protocol = 'v2',
		protocol_extension = 'user-authorized PQ ADC full-gallery squared L2; exact tie-aware; replaces pure Hamming for this variant only',
		retrain_network = False, refit_itq = False,
		normalization = 'same L2-normalized stage1 inputs; no normalization after ITQ projection',
		search = 'ADC: unquantized query, PQ-coded gallery, exhaustive ranking, float64 distance', device = args.device,
		input_sha256 = signatures, itq_result = str(oldfile), continuous_result = str(stage1file),
		comparisons = { 'continuous': stage1['directions'], 'itq_hamming': old['directions'] }, directions = { },
		storage_bytes = {
			'gallery_code_payload': sum(c.nbytes for c in codes.values()), 'pq_codebook_payload': pq.codebooks.nbytes,
			'itq_parameter_file': encoder.stat().st_size,
			'query_vector_payload': sum(projected['query_' + m].nbytes for m in codes)
		},
		runtime = { 'numpy': np.__version__, 'torch': torch.__version__ }
		)
	write_json(out / 'results.json', result)
	print('FITTED', out.name, 'seconds', round(fit_seconds, 2), flush = True)
	begin = time.perf_counter()
	for direction, qmod, gmod in [('I2T', 'image', 'text'), ('T2I', 'text', 'image')]:
		metrics, arrays = evaluate_adc(
			restored, projected['query_' + qmod], codes[gmod], labels[split['query']], labels[split['gallery']],
			split['seen_columns'], split['unseen_columns'], device = args.device
			)
		assert all(np.isfinite(v).all() for v in arrays.values())
		result['directions'][direction] = metrics
		np.savez_compressed(out / (direction + '_per_query.npz'), query_rows = split['query'], **arrays)
		write_json(out / 'results.json', result)
		print('EVALUATED', out.name, direction, 'unseen', metrics['unseen_semantics']['map_all'], flush = True)
	if result["bits"] == 32:
		from functools import partial
		from evaluation.supplement import evaluate_supplement
		data = dict(projected, gallery_image=codes["image"], gallery_text=codes["text"])
		evaluate_supplement(data,labels,split,split["excluded"],partial(evaluate_adc,restored),args.device,out/"supplement")
	for f, h in signatures.items(): assert sha(f) == h, f'输入在运行中改变: {f}'
	result.update(
		complete = True, evaluation_wall_seconds = time.perf_counter() - begin,
		codebook_sha256 = sha(out / 'codebook.npz'), codes_sha256 = sha(out / 'gallery_codes.npz')
		)
	write_json(out / 'results.json', result)
	return result


def main():
	p = argparse.ArgumentParser(description = __doc__)
	p.add_argument('--itq-root', type = Path, required = True);
	p.add_argument('--output', type = Path, required = True)
	p.add_argument('--method', default = 'PuXIM-ML');
	p.add_argument('--datasets', nargs = '+', default = ['mirflickr', 'coco2017', 'nuswide'])
	p.add_argument('--folds', nargs = '+', type = int, default=None);
	p.add_argument('--itq-dimension', type = int, default = 32)
	p.add_argument('--subspaces', type = int, default = 4);
	p.add_argument('--iterations', type = int, default = 50)
	p.add_argument('--seed', type = int, default = 2026);
	p.add_argument('--device', default = 'cuda:0')
	args = p.parse_args()

	torch.set_num_threads(2);
	torch.backends.cuda.matmul.allow_tf32 = False;
	torch.backends.cudnn.allow_tf32 = False
	if args.device.startswith('cuda'): torch.cuda.set_device(args.device)
	args.output.mkdir(parents = True, exist_ok = False)
	write_json(args.output / 'config.json', { k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() })
	results = []
	for dataset in args.datasets:
		for fold in folds_for(dataset,args.folds):
			folder = args.itq_root / f'{args.method}_{dataset}_fold{fold}_itq_{args.itq_dimension}bit'
			results.append(run_one(folder, args))
			write_json(
				args.output / 'results.json', dict(
					complete = len(results) == sum(len(folds_for(d,args.folds)) for d in args.datasets),
					expected = sum(len(folds_for(d,args.folds)) for d in args.datasets), runs = results
					)
				)
	print('COMPLETE', len(results), 'runs', flush = True)


if __name__ == '__main__': main()
