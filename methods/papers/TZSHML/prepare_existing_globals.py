"""复用已审计全局矩阵，只建立链接和本项目清单，不复制大数组。"""
import sys
from pathlib import Path as _RuntimePath

sys.path.insert(
	0, str(
		next(p for p in _RuntimePath(__file__).resolve().parents if (p / '零样本跨模态检索固定实验指导方案.md').is_file())
		)
	)
from tools.runtime.config import settings,folds_for,split_dir
import argparse, json, os
from pathlib import Path
import numpy as np
from run_fixed_fold import sha, validate_split


def main():
	p = argparse.ArgumentParser();
	p.add_argument('--data-root', type = Path, default = (settings()['data']));
	a = p.parse_args()
	for ds in ['mirflickr', 'coco2017', 'nuswide']:
		src = a.data_root / 'processed' / (ds + '_clip_global_v2')
		splits = split_dir(ds)
		out = a.data_root / 'features' / (ds + '_tzshml_v2')
		rows = np.load(src / 'row_indices.npy');
		y = np.load(splits / 'labels_task.npy')
		from tools.data_access.fixed_splits import validate_directory
		validate_directory(ds,splits)
		for fold in folds_for(ds):
			with np.load(splits / f'fold_{fold}.npz') as z: sp = dict(z)
			validate_split(sp, y)
			assert np.array_equal(rows, np.sort(sp['eligible']))
		assert np.array_equal(np.load(src / 'labels.npy'), y[rows])
		report = json.loads((src / 'report.json').read_text());
		assert report['status'] == 'complete'
		if out.exists():
			manifest = json.loads((out / 'manifest.json').read_text())
			assert manifest['complete'] and all(sha(out / n) == h for n, h in manifest['file_sha256'].items())
			print(ds, 'existing manifest verified', flush = True);
			continue
		out.mkdir(parents = True)
		for name, old in [('image.npy', 'image.npy'), ('text.npy', 'text.npy'), ('row_index.npy', 'row_indices.npy')]:
			source = (src / old).resolve()
			assert source.is_relative_to(a.data_root.resolve()), source
			if name != 'row_index.npy':
				arr = np.load(source, mmap_mode = 'r');
				assert arr.shape == (len(rows), 512) and np.isfinite(arr).all()
			os.symlink(source, out / name)
		record = dict(
			complete = True, rows = len(rows), dimension = 512, normalization = 'none; original CLIP globals',
			source = str(src), source_report = report,
			file_sha256 = { n: sha(out / n) for n in ['image.npy', 'text.npy', 'row_index.npy'] }
			)
		(out / 'manifest.json').write_text(json.dumps(record, indent = 2))
		print(ds, 'prepared', len(rows), flush = True)


if __name__ == '__main__': main()
