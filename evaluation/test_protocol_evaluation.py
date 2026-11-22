"""只测试受本次改动影响的正式评价接线与补充场景，不训练模型。"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from evaluation.metrics.hashing import evaluate_direction_v11
from evaluation.supplement import evaluate_supplement
from tools.runtime.evaluate_hash import load_codes, main as evaluate_hash


class ProtocolEvaluationTests(unittest.TestCase):
    def setUp(self):
        # 查询含混合、纯未见、纯已见；第三类无查询，用来检查缺失值。
        self.labels = np.array([[1, 1, 0], [0, 1, 0], [1, 0, 0],
                                [1, 0, 0], [1, 0, 0], [0, 1, 0],
                                [1, 1, 0], [0, 0, 1], [1, 0, 0]])
        self.split = dict(query=np.arange(3), gallery=np.arange(3, 9), train=np.array([3]),
                          seen_columns=np.array([0]), unseen_columns=np.array([1, 2]))
        self.checks = np.array([4])
        self.codes = {subset + '_' + mod: np.ones((len(self.split[subset]), 32), dtype=np.int8)
                      for subset in ('query', 'gallery') for mod in ('image', 'text')}

    def test_supplement_recomputes_relevance_and_preserves_missing_class(self):
        with tempfile.TemporaryDirectory() as temp:
            report = evaluate_supplement(self.codes, self.labels, self.split, self.checks,
                                         evaluate_direction_v11, 'cpu', Path(temp) / 'supplement')
            result = report['directions']['I2T']
            self.assertTrue(report['complete'])
            self.assertEqual(result['pure_unseen_gallery']['queries'], 1)
            self.assertEqual(result['pure_unseen_gallery']['gallery_count'], 2)
            self.assertEqual(result['exclude_train_and_checks']['gallery_count'], 4)
            self.assertEqual(result['per_unseen_class']['2']['status'], 'no_queries')
            self.assertIsNone(result['per_unseen_class']['2']['metrics'])
            with np.load(Path(temp) / 'supplement/I2T_exclude_train_and_checks_per_query.npz') as data:
                np.testing.assert_array_equal(data['gallery_rows'], np.array([5, 6, 7, 8]))
                np.testing.assert_array_equal(data['unseen'][:, 3], [2, 2, 0])
                np.testing.assert_array_equal(data['seen'][:, 3], [2, 0, 2])
            with np.load(Path(temp) / 'supplement/I2T_class_1_per_query.npz') as data:
                np.testing.assert_array_equal(data['unseen'][:, 3], [2, 2])

    def test_ties_change_by_design_and_unique_ranks_match_legacy(self):
        from evaluation.metrics.hashing import average_precision
        q = np.array([[1, 1]])
        labels = np.array([[1]])
        columns = np.array([0])
        empty = np.array([], dtype=int)
        tied = np.array([[1, 1], [1, 1]])
        relevance = np.array([[1], [0]])
        metrics, _ = evaluate_direction_v11(q, tied, labels, relevance, empty, columns, 'cpu')
        self.assertAlmostEqual(metrics['unseen_semantics']['map_all'], .75)
        old, _ = average_precision(relevance[:, 0], np.array([0, 1]))
        self.assertEqual(old, 1.)
        permuted, _ = evaluate_direction_v11(q, tied[::-1].copy(), labels, relevance[::-1].copy(), empty, columns, 'cpu')
        self.assertEqual(metrics, permuted)
        unique = np.array([[1, 1], [1, -1], [-1, -1]])
        relevance = np.array([[1], [0], [1]])
        actual, _ = evaluate_direction_v11(q, unique, labels, relevance, empty, columns, 'cpu')
        old, _ = average_precision(relevance[:, 0], np.arange(3))
        self.assertAlmostEqual(actual['unseen_semantics']['map_all'], old)
        self.assertAlmostEqual(actual['unseen_semantics']['map50'], old)

    def test_signed_msih_codes_align_rows_and_reject_zero(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'codes.npz'
            codes = {k: v[::-1] for k, v in self.codes.items()}
            rows = {k + '_rows': self.split[k][::-1] for k in ('query', 'gallery')}
            np.savez(path, **rows, **codes)
            loaded = load_codes(path, self.split, 'MSIH')
            for key in loaded:
                np.testing.assert_array_equal(loaded[key], self.codes[key])
            codes['query_image'][0, 0] = 0
            np.savez(path, **rows, **codes)
            with self.assertRaisesRegex(ValueError, '非法二值码'):
                load_codes(path, self.split, 'MSIH')

    def test_continuous_entry_requires_supplement_before_complete(self):
        from evaluation.api import evaluate_run
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            splits = root / 'splits'; splits.mkdir()
            for name in ('fold_1.npz', 'labels_task.npy', 'classes.json'):
                (splits / name).write_bytes(b'toy input signature')
            check_file = root / 'checks.npz'; check_file.write_bytes(b'toy check signature')
            source = root / 'features.npz'
            np.savez(source, query_rows=self.split['query'], gallery_rows=self.split['gallery'],
                     **{key + '_embeddings': value.astype(np.float32) for key, value in self.codes.items()})
            with patch('evaluation.api.fixed_split', return_value=(self.labels, self.split)), \
                 patch('evaluation.api.load_checks', return_value=(self.checks, check_file)):
                result = evaluate_run(source, splits, 'toy', 1, 'MDVAE', root / 'out', device='cpu')
            self.assertTrue(result['complete'] and result['main_complete'])
            self.assertEqual(result['supplementary']['status'], 'complete')
            self.assertIn(str(check_file), result['input_sha256'])
            self.assertTrue((root / 'out/supplement/results.json').is_file())

    def test_itq_stage_runs_32bit_supplement(self):
        from types import SimpleNamespace
        from tools.experiments.posthoc.run import run_one
        rng = np.random.default_rng(2024)
        split = dict(query=np.arange(3), gallery=np.arange(3, 43), train=np.arange(3, 23),
                     seen_columns=np.array([0]), unseen_columns=np.array([1]))
        labels = np.array([[1, 1], [0, 1], [1, 0]] + [[1, 0]] * 21 + [[0, 1]] * 19)
        features = {part + '_' + mod: rng.normal(size=(len(split[part]), 32)).astype(np.float32)
                    for part in ('query', 'gallery') for mod in ('image', 'text')}
        fit = (features['gallery_image'][:20], features['gallery_text'][:20], split['train'])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            check_file = root / 'checks.npz'; check_file.write_bytes(b'toy check signature')
            args = SimpleNamespace(output=root, seed=2024, itq_iterations=2, pilot=True,
                                   manifest=root / 'manifest.json', device='cpu')
            job = dict(method='toy', dataset='toy', fold=1, source='toy features')
            with patch('evaluation.supplement.load_checks', return_value=(np.array([23]), check_file)):
                result = run_one(job, labels, split, features, fit, 'itq', 32, args, {})
            self.assertTrue(result['complete'] and result['main_complete'])
            self.assertEqual(result['supplementary']['status'], 'complete')
            self.assertIn(str(check_file), result['input_sha256'])

    def test_hash_entry_writes_main_and_supplement_before_complete(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            splits = root / 'splits'; splits.mkdir()
            for name in ('fold_1.npz', 'labels_task.npy', 'classes.json'):
                (splits / name).write_bytes(b'toy input signature')
            checks = root / 'checks.npz'; checks.write_bytes(b'toy check signature')
            source = root / 'codes.npz'
            np.savez(source, query_rows=self.split['query'], gallery_rows=self.split['gallery'], **self.codes)
            args = ['evaluate_hash', '--source', str(source), '--splits', str(splits), '--output', str(root / 'out'),
                    '--dataset', 'toy', '--fold', '1', '--method', 'MSIH', '--seed', '2024', '--device', 'cpu']
            with patch('sys.argv', args), patch('tools.runtime.evaluate_hash.fixed_split', return_value=(self.labels, self.split)), \
                 patch('tools.runtime.evaluate_hash.load_checks', return_value=(self.checks, checks)):
                evaluate_hash()
            record = json.loads((root / 'out/results.json').read_text(encoding='utf-8'))
            self.assertTrue(record['complete'] and record['main_complete'])
            self.assertEqual(record['representation'], 'binary_hamming')
            self.assertEqual(record['supplementary']['status'], 'complete')
            self.assertTrue((root / 'out/supplement/I2T_class_1_per_query.npz').is_file())
            self.assertEqual(record['directions']['I2T']['mixed_unseen_semantics']['queries'], 1)


if __name__ == '__main__':
    unittest.main()
