from .model_ml import PuXIMML as Model, clip
import numpy as np

epochs = 40
lr = 1e-05
decay = 0.001
batch = 64

def sample_rows(corpus, rng):
	rows = []
	for _ in range(batch // 2):
		first = int(rng.choice(corpus.train));
		y = corpus.labels[first, corpus.seen]
		candidates = corpus.train[(corpus.labels[corpus.train][:, corpus.seen] * y).sum(1) == 0]
		rows.extend([first, int(rng.choice(candidates))])
	return np.asarray(rows)


def make_scheduler(optimizer):
	return None


def check_updates(model, changed):
	for prefix in ('student.', 'decoder.', 'text_to_patch.'):
		assert any(n.startswith(prefix) for n in changed), f"No update in {prefix}"
	assert all(p.grad is None for p in model.teacher.parameters())
