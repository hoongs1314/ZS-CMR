"""从已保存特征重新评价连续检索；不训练、不恢复历史ITQ流程。"""
import sys
from pathlib import Path as _RuntimePath

sys.path.insert(
	0, str(
		next(p for p in _RuntimePath(__file__).resolve().parents if (p / '零样本跨模态检索固定实验指导方案.md').is_file())
		)
	)
from tools.runtime.config import settings
import argparse
import json
from pathlib import Path
from evaluation.evaluate_features import evaluate_run, sha


def main():
	p = argparse.ArgumentParser(description = __doc__);
	p.add_argument('--output', type = Path, required = True)
	p.add_argument('--evaluation-output', type = Path, required = True)
	p.add_argument('--device', default = 'cuda:0');
	a = p.parse_args()
	cfg = json.loads((a.output / 'run.json').read_text());
	assert not cfg.get('smoke')
	assert sha(a.output / 'model_delta.pt') == cfg['checkpoint_sha256']
	for file, expected in cfg['provenance']['sha256'].items(): assert sha(file) == expected, file
	evaluate_run(
		a.output, (settings()['processed']) / (cfg['dataset'] + '_splits'),
		cfg['dataset'], cfg['fold'], cfg['method'].replace('+ITQ', ''), a.evaluation_output, a.device, cfg['seed']
		)


if __name__ == '__main__': main()
