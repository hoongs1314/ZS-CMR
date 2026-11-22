import argparse
from pathlib import Path
from evaluation.feature_io import ROOT, DATASETS, fixed_split, load_features, normalize, positions, sha, write_json
from evaluation.api import evaluate_run

def main():
	p = argparse.ArgumentParser(description = __doc__)
	for name in ['source', 'splits', 'output']: p.add_argument('--' + name, type = Path, required = True)
	p.add_argument('--dataset', choices = DATASETS, required = True);
	p.add_argument('--method', required = True)
	p.add_argument('--fold', type = int, choices = [1, 2, 3], required = True);
	p.add_argument('--device', default = 'cuda:0')
	p.add_argument('--seed', type = int, default = 2024)
	a = p.parse_args();
	evaluate_run(**vars(a))


if __name__ == '__main__': main()
