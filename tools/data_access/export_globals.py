"""复用当前协议固定索引和 MSIH 缓存，导出共同全局特征，不训练模型或重新划分。"""
import hashlib
import os
import json
import shutil
from pathlib import Path

import numpy as np
from scipy.io import savemat
from .catalog import MAT_SUBSETS


def sha(path):
	h = hashlib.sha256()
	with open(path, 'rb') as stream:
		for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
			h.update(block)
	return h.hexdigest()


def prepare(dataset, expected, destination, data_root, include_mat = False):
	base = Path(data_root) / 'processed' / (dataset + '_base')
	from tools.runtime.config import split_dir, folds_for, PROTOCOL
	splits = split_dir(dataset)
	features = Path(data_root) / 'features' / (dataset + '_clip_heads')
	meta = json.loads((features / 'metadata.json').read_text())
	report = json.loads((features / 'report.json').read_text())
	assert report['status'] == 'complete'
	from tools.data_access.fixed_splits import validate_splits, cache_columns
	labels, rows, hashes = validate_splits(splits,dataset)
	columns = cache_columns(dataset,json.loads((features/"splits/classes.json").read_text(encoding="utf8")))
	for name, digest in meta['base_sha256'].items():
		assert sha(base / name) == digest, name
	labels = np.load(splits / 'labels_task.npy', allow_pickle = False)
	samples = [json.loads(line) for line in (base / 'samples.jsonl').open()]
	manifests = [json.loads(line) for line in (features / 'manifest.jsonl').open()]
	by_row = { int(x['row_index']): x for x in manifests }
	assert len(by_row) == len(manifests)
	folds = []
	counts = []
	for fold in folds_for(dataset):
		with np.load(splits / ('fold_%d.npz' % fold)) as archive:
			f = { key: archive[key] for key in archive.files }
		train, query, gallery = (f[k] for k in ('train', 'query', 'gallery'))
		seen, unseen = f['seen_columns'], f['unseen_columns']
		assert set(f['eligible'].tolist()) <= set(by_row)
		folds.append(f)
		counts.append(
			{
				'fold': fold, 'train': len(train), 'query': len(query),
				'gallery': len(gallery), 'seen_classes': len(seen),
				'unseen_classes': len(unseen),
				'mixed_queries': int((labels[query][:, seen].any(1) & labels[query][:, unseen].any(1)).sum())
			}
			)
	rows = np.sort(folds[0]['eligible'])
	assert len(rows) <= meta['eligible_count'] == report['selected']
	# 旧全局缓存只复用已签名的冻结张量 逐行映射后重建标签和所有折
	legacy = base.parent / (dataset + "_clip_global")
	cache = None
	if PROTOCOL == "v2" and (legacy / "report.json").is_file():
		from .gzsl_v2 import open_features
		source = json.loads((legacy / "report.json").read_text(encoding="utf8"))
		if source["source_metadata_sha256"] != sha(features / "metadata.json"):
			raise ValueError("全局缓存和头特征来源不一致")
		for name in ("row_indices.npy","labels.npy","image.npy","text.npy"):
			if sha(legacy/name) != source["output_sha256"][name]:
				raise ValueError(f"旧冻结张量签名不符 {name}")
		cache = open_features(dataset,legacy,splits.parent)
	destination.mkdir(parents = True, exist_ok = False)
	shutil.copyfile(splits / 'classes.json', destination / 'classes.json')
	# v1 的签名由 config 下的两份清单维护 只有 v2 随折提供协议文件
	if PROTOCOL == 'v2':
		shutil.copyfile(splits / 'protocol.json', destination / 'protocol.json')
	for fold in folds_for(dataset):
		shutil.copyfile(splits / ('fold_%d.npz' % fold), destination / ('fold_%d.npz' % fold))
	np.save(destination / 'row_indices.npy', rows)
	np.save(destination / 'labels.npy', labels[rows])
	# 行号和顺序完全一致时只链接冻结张量 标签和折文件始终重新写入
	linked = cache is not None and os.name == 'posix' and np.array_equal(np.load(legacy/'row_indices.npy'), rows)
	if linked:
		for name in ('image.npy', 'text.npy'):
			(destination / name).symlink_to((legacy / name).resolve())
		image, text = cache.image, cache.text
	else:
		image = np.lib.format.open_memmap(destination / 'image.npy', mode='w+', dtype='float32', shape=(len(rows),512))
		text = np.lib.format.open_memmap(destination / 'text.npy', mode='w+', dtype='float32', shape=(len(rows),512))
	with (destination / 'samples.jsonl').open('w') as out:
		for index, row in enumerate(rows):
			entry = by_row[int(row)]
			sample = samples[int(row)]
			assert sample['row_index'] == int(row)
			assert sample['sample_id'] == entry['sample_id']
			if cache is not None:
				if not linked:
					pos = cache.positions[row]
					image[index], text[index] = cache.image[pos], cache.text[pos]
			else:
				path = (features / entry['feature_path']).resolve()
				assert features.resolve() in path.parents
				item = np.load(path, allow_pickle = True).item()
				assert item['row_index'] == row and item['sample_id'] == sample['sample_id']
				assert np.array_equal(item['label'].reshape(-1)[columns], labels[row])
				for key, heads in [('image_attn', 144), ('text_attn', 96)]:
					a = item[key]
					assert a.shape == (1, heads, 512) and a.dtype == np.float32 and np.isfinite(a).all()
				for key, target in [('image_feat', image), ('text_feat', text)]:
					a = item[key]
					assert a.shape == (1, 512) and a.dtype == np.float32 and np.isfinite(a).all()
					target[index] = a[0]
			out.write(json.dumps({ 'offset': index, 'row_index': int(row), 'sample_id': sample['sample_id'] }) + '\n')
			if (index + 1) % 10000 == 0:
				print(dataset, index + 1, '/', len(rows), flush = True)
	if not linked:
		image.flush()
		text.flush()
	# MATLAB 使用从 1 开始的紧凑数组下标，global row_index 始终保留为零基。
	mat = { 'image': image, 'text': text, 'labels': labels[rows], 'row_indices': rows }
	for index, fold in enumerate(folds, 1):
		for key in MAT_SUBSETS:
			mat['fold%d_%s' % (index, key)] = np.searchsorted(rows, fold[key]) + 1
		for key in ('seen_columns', 'unseen_columns'):
			mat['fold%d_%s' % (index, key)] = fold[key] + 1
	if include_mat:
		savemat(destination / 'dataset.mat', mat, do_compression = False)
	out_report = {
		'status': 'complete', 'dataset': dataset, 'samples': len(rows), 'folds': counts,
		'source_features': str(features), 'source_metadata_sha256': sha(features / 'metadata.json'),
		'split_sha256': hashes, 'global_features': 'raw frozen CLIP ViT-B/16, no new normalization',
		'all_feature_arrays_validated': True, 'frozen_tensor_links': linked,
		'output_sha256': { p.name: sha(p) for p in destination.iterdir() if p.is_file() }
	}
	(destination / 'report.json').write_text(json.dumps(out_report, indent = 2))
	print(json.dumps(out_report), flush = True)
