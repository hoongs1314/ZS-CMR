"""各项目的 v1.1 重评入口：调用本项目指标模块，仅读取旧输出，不训练。"""
import sys
from pathlib import Path as _RuntimePath

sys.path.insert(
	0, str(
		next(p for p in _RuntimePath(__file__).resolve().parents if (p / '零样本跨模态检索固定实验指导方案.md').is_file())
		)
	)
from tools.runtime.config import settings
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch


def sha(path):
	h = hashlib.sha256()
	with open(path, 'rb') as stream:
		for block in iter(lambda: stream.read(8 * 1024 * 1024), b''): h.update(block)
	return h.hexdigest()


def main():
	"""阻止旧实验诊断直接使用历史索引"""
	raise SystemExit("仅留存旧协议实现。v2 正式码请使用 python -m tools.runtime.evaluate_hash")


def _historical_main():
	p = argparse.ArgumentParser();
	p.add_argument('--plan', required = True);
	p.add_argument('--output', required = True)
	p.add_argument('--device', default = 'cuda:0');
	a = p.parse_args()
	project = Path(__file__).resolve().parent
	if project.name == 'AG-MIH-reproduce':
		from agmih.gzsl_metrics import evaluate_direction_v11
		metric_file = project / 'agmih/gzsl_metrics.py'
	else:
		from gzsl_metrics import evaluate_direction_v11
		metric_file = project / 'gzsl_metrics.py'
	torch.set_num_threads(4);
	torch.backends.cuda.matmul.allow_tf32 = False
	torch.backends.cudnn.allow_tf32 = False
	jobs = json.loads(Path(a.plan).read_text());
	out = Path(a.output);
	out.mkdir(parents = True, exist_ok = True)
	results = []
	for job in jobs:
		start = time.time();
		folder = Path(job['folder']);
		kind = job['kind'];
		bits = job['bits']
		# 读取各方法已经保存的表示；MDVAE 只读取原投影，禁止重新随机生成。
		if kind == 'msih':
			f = folder / 'hash_codes.npz';
			z = dict(np.load(f));
			arrays = { k: z[k] for k in ['query_image', 'query_text', 'gallery_image', 'gallery_text'] };
			files = [f]
		elif kind == 'jfse':
			f = folder / 'codes.npz'
			with np.load(f) as raw:
				z = { k: raw[k] for k in ['query_rows', 'gallery_rows'] }
				arrays = { k: raw[k + '_codes'] for k in ['query_image', 'query_text', 'gallery_image', 'gallery_text'] }
			files = [f, folder / 'hash_projection.npy']
		elif kind == 'mdvae':
			f = folder / 'embeddings.npz';
			z = dict(np.load(f));
			proj = folder / f'projection_{bits}bit.npy';
			rotation = np.load(proj)
			arrays = { k: np.where(z[k + '_embeddings'] @ rotation > 0, 1, -1).astype(np.int8) for k in
								 ['query_image', 'query_text', 'gallery_image', 'gallery_text'] };
			files = [f, proj]
		else:
			f = folder / 'codes_and_ranks.npz';
			z = dict(np.load(f));
			files = [f]
			arrays = { k: z[k + ('_code_sums' if k.endswith('image') else '_codes')] for k in
								 ['query_image', 'query_text', 'gallery_image', 'gallery_text'] }
		sd = (settings()['processed']) / (job['dataset'] + '_splits')
		labels = np.load(sd / 'labels_task.npy');
		split = dict(np.load(sd / f"fold_{job['fold']}.npz"))
		for subset in ['query', 'gallery']:
			assert np.array_equal(np.sort(z[subset + '_rows']), np.sort(split[subset]))
		assert len(z['query_rows']) == 4000 and len(split['train']) == 5000
		assert not labels[split['train']][:, split['unseen_columns']].any()
		files.extend([sd / 'labels_task.npy', sd / f"fold_{job['fold']}.npz", metric_file, Path(__file__)])
		fingerprints = { str(f): sha(f) for f in files }
		name = f"{job['method']}_{job['dataset']}_fold{job['fold']}_{bits}bit"
		result = { k: job[k] for k in ['method', 'dataset', 'fold', 'bits'] }
		result.update(
			protocol = 'tie-aware', training_status = '已有模型输出重评', training = False, input_sha256 = fingerprints,
			directions = { }
			)
		saved = { 'query_rows': z['query_rows'], 'gallery_rows': z['gallery_rows'] }
		for direction, qm, gm in [('I2T', 'image', 'text'), ('T2I', 'text', 'image')]:
			metrics, values = evaluate_direction_v11(
				arrays['query_' + qm], arrays['gallery_' + gm], labels[z['query_rows']], labels[z['gallery_rows']],
				split['seen_columns'], split['unseen_columns'], a.device
				)
			result['directions'][direction] = metrics
			for scope, v in values.items(): saved[direction + '_' + scope] = v
		assert all(sha(f) == h for f, h in fingerprints.items())
		np.savez_compressed(out / (name + '_queries.npz'), **saved)
		result['query_output_sha256'] = sha(out / (name + '_queries.npz'));
		result['elapsed_seconds'] = time.time() - start
		(out / (name + '.json')).write_text(json.dumps(result, ensure_ascii = False, indent = 2));
		results.append(result)
		(out / 'results.json').write_text(
			json.dumps(
				{ 'complete': len(results) == len(jobs), 'jobs': len(results), 'expected': len(jobs), 'results': results },
				ensure_ascii = False
				)
			)
		print(name, len(results), len(jobs), round(time.time() - start, 2), flush = True)


if __name__ == '__main__': main()
