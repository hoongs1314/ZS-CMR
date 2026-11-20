"""接口级测试，不训练模型，不使用伪造结果填充实验表。"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from fixed_three_fold import load_codes, summary, positions, evaluate_direction_v11


class IntegrationTests(unittest.TestCase):
	def test_rows_are_reordered_and_zero_codes_rejected(self):
		with tempfile.TemporaryDirectory() as temp:
			path = Path(temp) / "codes.npz"
			np.savez(path, rows = [2, 0, 1], image_codes = [[1, -1], [-1, 1], [1, 1]])
			rows, codes = load_codes(path, np.arange(3))
			np.testing.assert_array_equal(codes[positions(rows, [0, 2])], [[-1, 1], [1, -1]])
			np.savez(path, rows = [0, 1, 2], image_codes = [[0, 1], [1, 1], [1, -1]])
			with self.assertRaises(ValueError):
				load_codes(path, np.arange(3))

	def test_ties_and_mixed_semantics(self):
		q = np.array([[1, 1], [1, -1], [-1, 1]])
		g = np.array([[1, 1], [1, 1], [-1, -1], [1, -1]])
		ql = np.array([[1, 0], [0, 1], [1, 1]])
		gl = np.array([[1, 0], [0, 1], [1, 1], [0, 1]])
		first, arrays = evaluate_direction_v11(q, g, ql, gl, [0], [1], device = "cpu")
		order = [3, 1, 0, 2]
		second, other = evaluate_direction_v11(q, g[order], ql, gl[order], [0], [1], device = "cpu")
		self.assertEqual(first, second)
		for key in arrays:
			np.testing.assert_allclose(arrays[key], other[key])
		self.assertEqual(first["seen_semantics"]["queries"], 2)
		self.assertEqual(first["unseen_semantics"]["queries"], 2)
		self.assertEqual(first["pure_unseen"]["queries"], 1)
		self.assertEqual(first["mixed_unseen_semantics"]["queries"], 1)
		self.assertNotEqual(arrays["seen"][2, 0], arrays["unseen"][2, 0])

	def test_three_fold_mean_preserves_missing(self):
		folds = [{ "seen_semantics": dict(map_all = x, p50 = None, map50 = x) }
						 for x in (0.1, 0.3, 0.8)]
		self.assertAlmostEqual(summary(folds)["seen_semantics"]["map_all"], 0.4)
		self.assertIsNone(summary(folds)["seen_semantics"]["p50"])


if __name__ == "__main__":
	unittest.main()
