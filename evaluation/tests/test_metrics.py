import importlib.util
from pathlib import Path
import unittest
import numpy as np
from evaluation.metrics import hashing, continuous

ROOT = Path(__file__).resolve().parents[2]

class PublicMetricsTests(unittest.TestCase):
    def test_hashing_matches_original(self):
        spec = importlib.util.spec_from_file_location('original_metrics', ROOT / 'methods/papers/MSIH/gzsl_metrics.py')
        original = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(original)
        rng = np.random.default_rng(2024)
        q = rng.choice([-1, 1], (6, 8))
        g = rng.choice([-1, 1], (15, 8))
        ql = rng.integers(0, 2, (6, 4))
        gl = rng.integers(0, 2, (15, 4))
        args = (q, g, ql, gl, np.array([0, 1]), np.array([2, 3]))
        expected = original.evaluate_direction_v11(*args, device='cpu')
        actual = hashing.evaluate_direction_v11(*args, device='cpu')
        self.assertEqual(expected[0], actual[0])
        for key in expected[1]:
            np.testing.assert_array_equal(expected[1][key], actual[1][key])

    def test_continuous_ties_are_permutation_invariant(self):
        scores = np.array([1., 1., .5, .5])
        labels = np.array([1, 0, 1, 0])
        perm = np.array([1, 0, 3, 2])
        np.testing.assert_array_equal(continuous.score_row(scores, labels), continuous.score_row(scores[perm], labels[perm]))

if __name__ == '__main__':
    unittest.main()
