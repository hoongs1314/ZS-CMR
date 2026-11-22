from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from methods.papers._shared.paired_training import encode_all, seed_all, main as train

def sample_pk(corpus, rng, p=6, k=4):
	from methods.papers.DePro.training import sample_rows
	return sample_rows(corpus, rng, p, k)

def main():
	train(recovery=False)

if __name__ == '__main__':
	main()
