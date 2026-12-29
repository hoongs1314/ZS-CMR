"""共享后置哈希入口：默认生成计划，--execute后拟合并用公共汉明评分器评价。"""
import argparse
from tools.runtime.config import folds_for, PROTOCOL, MANIFEST_ID
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from evaluation.api import ROOT, sha, write_json, fixed_split, load_features
from evaluation.metrics.hashing import evaluate_direction_v11
from .agh import AnchorGraphHash
from .bihalf import BiHalfHash
from .features import training_pairs, pack, diagnostics
from .itq import ITQHash
from .spectral import SpectralHash

GROUPS = ['seen_semantics', 'unseen_semantics', 'pure_unseen', 'mixed_unseen_semantics']
ENCODERS = { 'bihalf': BiHalfHash, 'sh': SpectralHash, 'itq': ITQHash, 'agh': AnchorGraphHash }


def encoder_config(encoder, args):
	if encoder == 'bihalf':
		return dict(epochs = args.epochs, batch_size = args.batch_size, lr = args.lr, gamma = args.gamma, seed = args.seed)
	if encoder == 'itq':
		return dict(iterations = args.itq_iterations, seed = args.seed)
	if encoder == 'agh':
		return dict(
			anchors = args.agh_anchors, neighbors = args.agh_neighbors, iterations = args.agh_iterations, seed = args.seed
			)
	return { }


def unsupported_jobs(jobs, encoders, bits):
	return [dict(
		method = j['method'], dataset = j['dataset'], fold = j['fold'], encoder = 'itq', bits = b,
		reason = f"PCA-ITQ码长超过特征维度{j['feature_dimension']}"
		)
					for j in jobs for b in bits if 'itq' in encoders and b > j['feature_dimension']]


def verify(signatures):
	for file, digest in signatures.items():
		if sha(file) != digest:
			raise ValueError('输入签名改变: ' + file)


def select_jobs(manifest, methods, datasets, folds):
	if not manifest.get('complete'):
		raise ValueError('阶段1来源清单未完成审核')
	jobs = [j for j in manifest['jobs'] if (not methods or j['method'] in methods)
					and (not datasets or j['dataset'] in datasets) and j['fold'] in folds_for(j['dataset'],folds)]
	if not jobs:
		raise ValueError('没有匹配的阶段1来源')
	expected = { (m, d, f) for m in (methods or sorted({ j['method'] for j in jobs }))
							 for d in (datasets or sorted({ j['dataset'] for j in jobs })) for f in folds_for(d,folds) }
	actual = [(j['method'], j['dataset'], j['fold']) for j in jobs]
	if len(set(actual)) != len(actual) or set(actual) != expected:
		raise ValueError('来源清单有重复或缺少请求的模型/数据集/折组合')
	return jobs


def continuous_reference(job, folder, files):
	path = folder / f"{job['method']}_{job['dataset']}_fold{job['fold']}" / 'results.json'
	result = json.loads(path.read_text(encoding = 'utf-8'))
	if not result.get('complete') or result.get('stage') != 1 or result.get('protocol') != PROTOCOL or result.get('manifest_id') != MANIFEST_ID:
		raise ValueError('需要已完成的同协议阶段1连续结果')
	for key in ['method', 'dataset', 'fold', 'seed']:
		if result[key] != job[key]:
			raise ValueError('阶段1结果身份不匹配')
	# 绑定阶段1使用过的特征、标签及索引，禁止将后来改动的划分当作同一次实验。
	for file in files:
		expected = result['input_sha256'].get(str(file))
		if expected is None or sha(file) != expected:
			raise ValueError('阶段1与阶段2输入不一致: ' + str(file))
	return path, result


def summary(output, results, expected, pilot):
	write_json(
		output / 'results.json', dict(
			protocol = PROTOCOL, manifest_id = MANIFEST_ID, stage = 2, pilot = pilot, complete = len(results) == expected,
			completed = len(results), expected = expected, runs = results
			)
		)
	rows = []
	for r in results:
		for direction in ['I2T', 'T2I']:
			for group in GROUPS:
				m = r['directions'][direction][group]
				rows.append(
					[
						r['method'], r['dataset'], r['fold'], r['encoder'], r['bits'], direction, group,
						m['map_all'], m['p50'], m['map50'], r['pilot']
					]
					)
	with (output / 'summary.csv').open('w', encoding = 'utf-8-sig', newline = '') as f:
		w = csv.writer(f);
		w.writerow(
			['method', 'dataset', 'fold', 'encoder', 'bits', 'direction', 'group', 'mAP@ALL', 'P@50', 'mAP@50', 'pilot']
			);
		w.writerows(rows)


def run_one(job, labels, split, features, fit, encoder, bits, args, signatures):
	out = args.output / f"{job['method']}_{job['dataset']}_fold{job['fold']}_{encoder}_{bits}bit"
	out.mkdir(exist_ok = False)
	image, text, rows = fit
	cls = ENCODERS[encoder]
	kwargs = encoder_config(encoder, args)
	model = cls(bits, **kwargs)
	result = dict(
		method = job['method'], dataset = job['dataset'], fold = job['fold'], encoder = encoder, bits = bits,
		seed = args.seed, stage = 2, pilot = args.pilot, protocol = PROTOCOL, manifest_id = MANIFEST_ID, complete = False,
		source = job['source'], stage1_manifest = str(args.manifest.resolve()), stage1_provenance = job,
		feature_dimension = image.shape[1], fit_pairs = len(rows), query_count = len(split['query']),
		gallery_count = len(split['gallery']), normalization = 'L2 per vector; same as stage1',
		shared_modal_mapping = True, zero_threshold = '>=0 gives +1',
		pair_sampling = 'II:TT:IT=1:1:2 with replacement' if encoder == 'bihalf' else None,
		device = args.device, runtime = dict(numpy = np.__version__, torch = torch.__version__, cuda = torch.version.cuda),
		fit_config = kwargs, input_sha256 = signatures,
		ties = 'pure Hamming; exact tie-aware expected AP; no continuous reranking', directions = { }
		)
	write_json(out / 'results.json', result)
	np.save(out / 'fit_rows.npy', rows, allow_pickle = False)
	started = time.perf_counter()
	if encoder == 'bihalf':
		model.fit(image, text, args.device)
		result['parameter_change_l2'] = model.parameter_change_l2
	else:
		model.fit(image, text)
	result['fit_seconds'] = time.perf_counter() - started
	write_json(out / 'fit_history.json', model.history)
	model.save(out / 'encoder.npz')
	restored = cls.load(out / 'encoder.npz')
	started = time.perf_counter();
	codes = { }
	for key, x in features.items():
		# 分块控制峰值内存；与单条和异序输入做真实特征一致性核对。
		blocks = [restored.encode(x[n:n + 2048]) for n in range(0, len(x), 2048)]
		codes[key] = np.concatenate(blocks)
		sample = np.unique(np.linspace(0, len(x) - 1, min(17, len(x)), dtype = int))
		if not np.array_equal(codes[key][sample], model.encode(x[sample])):
			raise ValueError('保存重载或分块编码不一致')
		if not np.array_equal(codes[key][sample], np.concatenate([restored.encode(x[n:n + 1]) for n in sample])):
			raise ValueError('单条与批量编码不一致')
	result['encode_seconds'] = time.perf_counter() - started
	result['encoding_checks'] = dict(reload_exact = True, single_batch_exact = True, strict_binary = True)
	result['diagnostics'] = { key: diagnostics(code) for key, code in codes.items() }
	result['paired_query_hamming_fraction'] = float((codes['query_image'] != codes['query_text']).mean())
	if encoder == 'sh':
		result['outside_training_box'] = { key: model.outside_fraction(x) for key, x in features.items() }
	np.savez_compressed(
		out / 'codes_packed.npz', bits = bits, query_rows = split['query'], gallery_rows = split['gallery'], train_rows=split['train'], **({'excluded_rows': split['excluded']} if 'excluded' in split else {}),
		**{ key: pack(code) for key, code in codes.items() }
		)
	result['storage_bytes'] = dict(
		parameters = (out / 'encoder.npz').stat().st_size,
		packed_codes_file = (out / 'codes_packed.npz').stat().st_size,
		gallery_codes_payload = sum(pack(codes['gallery_' + mod]).nbytes for mod in ['image', 'text'])
		)
	started = time.perf_counter()
	for direction, qmod, gmod in [('I2T', 'image', 'text'), ('T2I', 'text', 'image')]:
		metrics, arrays = evaluate_direction_v11(
			codes['query_' + qmod], codes['gallery_' + gmod],
			labels[split['query']], labels[split['gallery']], split['seen_columns'], split['unseen_columns'],
			device = args.device
			)
		if not all(np.isfinite(v).all() for v in arrays.values()):
			raise FloatingPointError('逐查询评分出现非有限值')
		result['directions'][direction] = metrics
		np.savez_compressed(out / (direction + '_per_query.npz'), query_rows = split['query'], **arrays)
		write_json(out / 'results.json', result)
	result['main_complete'] = True
	write_json(out / 'results.json', result)
	if bits == 32:
		from evaluation.supplement import load_checks, evaluate_supplement
		checks, check_file = load_checks(job['dataset'], job['fold'], labels, split)
		signatures[str(check_file)] = sha(check_file)
		signatures[str(ROOT / 'evaluation/supplement.py')] = sha(ROOT / 'evaluation/supplement.py')
		evaluate_supplement(codes, labels, split, checks, evaluate_direction_v11, args.device, out / 'supplement')
		result['supplementary'] = dict(status='complete', results='supplement/results.json')
	else:
		result['supplementary'] = dict(status='not_required_at_this_code_length')
	result['evaluation_wall_seconds'] = time.perf_counter() - started  # 含相关性与指标计算，不冒充纯检索耗时。
	verify(signatures)
	result.update(
		complete = True, parameters_sha256 = sha(out / 'encoder.npz'), codes_sha256 = sha(out / 'codes_packed.npz')
		)
	write_json(out / 'results.json', result)
	print('COMPLETE', out.name, 'fit_seconds', round(result['fit_seconds'], 2), flush = True)
	return result


def main():
	p = argparse.ArgumentParser(description = __doc__)
	p.add_argument('--manifest', type = Path, required = True, help = '阶段1审核清单，包含jobs和来源签名')
	p.add_argument('--output', type = Path, required = True)
	p.add_argument('--stage1-results', type = Path, help = '默认与manifest同目录；用于校验阶段1原始索引签名')
	p.add_argument('--methods', nargs = '+');
	p.add_argument('--datasets', nargs = '+')
	p.add_argument('--folds', type = int, nargs = '+', choices=(1,2,3,4), default=None)
	p.add_argument('--encoders', nargs = '+', choices = ENCODERS, default = ['itq'])
	p.add_argument('--bits', type = int, nargs = '+', choices = [16, 32, 64, 128], default = None)
	p.add_argument('--device', default = 'cuda:0')
	p.add_argument('--seed', type = int, default = 2026)
	p.add_argument('--epochs', type = int, default = 100);
	p.add_argument('--batch-size', type = int, default = 32)
	p.add_argument('--lr', type = float, default = 1e-4);
	p.add_argument('--gamma', type = float, default = 6.)
	p.add_argument('--itq-iterations', type = int, default = 50)
	p.add_argument('--agh-anchors', type = int, default = 300)
	p.add_argument('--agh-neighbors', type = int, default = 2)
	p.add_argument('--agh-iterations', type = int, default = 20)
	p.add_argument('--pilot', action = 'store_true');
	p.add_argument('--fit-limit', type = int)
	p.add_argument('--execute', action = 'store_true')
	args = p.parse_args()
	if args.seed != 2026:
		p.error("后置拟合种子必须为 2026")
	if args.fit_limit is not None and not args.pilot:
		p.error('--fit-limit必须显式带--pilot，以免混入完整训练结果')
	if args.output.exists():
		raise FileExistsError(args.output)
	guide = ROOT / '零样本跨模态检索固定实验指导方案.md'
	if args.stage1_results is None:
		args.stage1_results = args.manifest.parent
	manifest = json.loads(args.manifest.read_text(encoding = 'utf-8'))
	jobs = select_jobs(manifest, args.methods, args.datasets, args.folds)
	explicit_bits = args.bits is not None
	if not explicit_bits:
		args.bits = [16, 32, 64, 128]
	expected = len(jobs) * len(args.encoders) * len(args.bits)
	unsupported = unsupported_jobs(jobs, args.encoders, args.bits)
	if not explicit_bits:
		expected -= len(unsupported)
	# 先验证构造参数，避免正式拟合一部分后才发现参数无效。
	for encoder in args.encoders:
		for bits in args.bits:
			ENCODERS[encoder](bits, **encoder_config(encoder, args))
	args.output.mkdir(parents = True, exist_ok = False)
	write_json(
		args.output / 'plan.json', dict(
			config = { k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() },
			jobs = jobs, expected = expected, stage = 2, pilot = args.pilot, unsupported = unsupported
			)
		)
	if not args.execute:
		print('PLAN ONLY', expected, args.output);
		return
	if explicit_bits and unsupported:
		raise ValueError('请求含ITQ不支持的码长，详见plan.json的unsupported；请拆分码长后运行')
	torch.set_num_threads(2)
	torch.backends.cuda.matmul.allow_tf32 = False;
	torch.backends.cudnn.allow_tf32 = False
	if args.device.startswith('cuda'):
		torch.cuda.set_device(args.device)
	results = []
	source_files = list(Path(__file__).parent.glob('*.py')) + [
		ROOT / 'evaluation/evaluate_features.py', ROOT / 'evaluation/metrics/hashing.py', guide, args.manifest,
		Path(__file__).parent / 'SOURCES.json'
	]
	summary(args.output, results, expected, args.pilot)
	try:
		for job in jobs:
			signatures = job['training_sha256'] | job['feature_sha256']
			verify(signatures)
			labels, split = fixed_split(job['splits'], job['dataset'], job['fold'])
			if 32 in args.bits:
				from evaluation.supplement import load_checks
				load_checks(job['dataset'], job['fold'], labels, split)
			features, files = load_features(job['source'], split)
			if features['query_image'].shape[1] != job['feature_dimension']:
				raise ValueError('阶段1特征维度改变')
			split_files = [
				Path(job['splits']) / f"fold_{job['fold']}.npz", Path(job['splits']) / 'labels_task.npy',
				Path(job['splits']) / 'classes.json'
			]
			reference_path, reference = continuous_reference(job, args.stage1_results, files + split_files)
			signatures = signatures | { str(f): sha(f) for f in files + source_files + split_files + [reference_path] }
			job = job | dict(continuous_result = str(reference_path))
			fit = training_pairs(features, split, args.fit_limit, args.seed)
			for encoder in args.encoders:
				for bits in args.bits:
					if encoder == 'itq' and bits > job['feature_dimension']:
						continue
					results.append(run_one(job, labels, split, features, fit, encoder, bits, args, signatures))
					summary(args.output, results, expected, args.pilot)
			del features, fit
	except Exception as error:
		write_json(
			args.output / 'failure.json', dict(type = type(error).__name__, error = str(error), completed = len(results))
			)
		raise


if __name__ == '__main__':
	main()
