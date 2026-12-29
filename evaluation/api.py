import time
from pathlib import Path
import numpy as np
from tools.runtime.config import MANIFEST_ID, PROTOCOL
from evaluation.metrics.continuous import evaluate_cosine
from evaluation.supplement import load_checks, evaluate_supplement
from evaluation.feature_io import ROOT, DATASETS, fixed_split, load_features, normalize, positions, sha, write_json

def evaluate_run(source, splits, dataset, fold, method, output, device = 'cuda:0', seed = 2026, provenance = None):
	import torch

	torch.set_num_threads(2);
	torch.backends.cuda.matmul.allow_tf32 = False;
	torch.backends.cudnn.allow_tf32 = False
	if device.startswith('cuda'): torch.cuda.set_device(device)
	output = Path(output)
	if output.exists(): raise FileExistsError(output)
	guide = ROOT / '零样本跨模态检索固定实验指导方案.md'
	labels, split = fixed_split(splits, dataset, fold);
	features, files = load_features(source, split)
	checks, checks_file = load_checks(dataset, fold, labels, split)
	files += [
		Path(splits) / f'fold_{fold}.npz', Path(splits) / 'labels_task.npy', Path(splits) / 'classes.json', guide,
		checks_file, ROOT / "evaluation/supplement.py", Path(__file__), ROOT / "evaluation/feature_io.py", ROOT / 'evaluation/metrics/continuous.py', ROOT / 'evaluation/metrics/hashing.py'
	]
	if PROTOCOL == "v1":
		files.append(ROOT / "docs/configuration/protocol_v1.md")
	started = time.time();
	output.mkdir(parents = True)
	result = dict(
		method = method, dataset = dataset, fold = fold, seed = seed, stage = 1, representation = 'continuous_cosine',
		feature_dimension = features['query_image'].shape[1], protocol = PROTOCOL, manifest_id=MANIFEST_ID, device = device,
		normalization = 'L2 per vector; no fitted statistics', ties = 'exact equal scores; expected AP',
		source = str(Path(source).resolve()), input_sha256 = { str(p): sha(p) for p in files },
		provenance = provenance, complete = False, directions = { }
		)
	write_json(output / 'results.json', result)
	for direction, qmod, gmod in [('I2T', 'image', 'text'), ('T2I', 'text', 'image')]:
		metrics, arrays = evaluate_cosine(
			features['query_' + qmod], features['gallery_' + gmod],
			labels[split['query']], labels[split['gallery']], split['seen_columns'], split['unseen_columns'], device
			)
		assert all(np.isfinite(v).all() for v in arrays.values())
		result['directions'][direction] = metrics
		np.savez_compressed(
			output / (direction + '_per_query.npz'), query_rows = split['query'], gallery_rows = split['gallery'], **arrays
			)
		write_json(output / 'results.json', result)
		print('EVALUATED', method, dataset, fold, direction, round(time.time() - started, 1), flush = True)
	result['main_complete'] = True
	write_json(output / 'results.json', result)
	evaluate_supplement(features, labels, split, checks, evaluate_cosine, device, output / 'supplement')
	if any(sha(p) != h for p, h in result['input_sha256'].items()):
		raise ValueError('评价期间输入变化')
	result.update(complete = True, supplementary = dict(status='complete', results='supplement/results.json'), elapsed_seconds = time.time() - started)
	write_json(output / 'results.json', result)
	return result
