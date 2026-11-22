from .model_ml import DeProML as Model, clip
import numpy as np

epochs = 10
lr = 0.001
decay = 0.0
batch = 24

def sample_rows(corpus, rng, p = 6, k = 4):
	selected = rng.choice(corpus.seen, min(p, len(corpus.seen)), replace = False)
	rows = []
	for c in selected:
		choices = corpus.train[corpus.labels[corpus.train, c] > 0]
		rows.extend(rng.choice(choices, k, replace = len(choices) < k).tolist())
	return np.asarray(rows, dtype = np.int64)




def make_scheduler(optimizer):
	from torch.optim.lr_scheduler import CosineAnnealingLR
	return CosineAnnealingLR(optimizer, epochs)


def check_updates(model, changed):
	for prefix in ('text_asp.', 'visual_udp.', 'class_prompt.'):
		assert any(n.startswith(prefix) for n in changed), f"No update in {prefix}"
