"""合成输入的算法约束、持久化与公共评价接入检查；不产生正式实验指标。"""
import ast
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from .itq import ITQHash
from .agh import AnchorGraphHash
from .run import run_one, unsupported_jobs
from .summarize import aggregate, FIELDS


class ITQAGHTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        rng = np.random.default_rng(12)
        self.image = rng.normal(size=(80, 16))
        self.text = self.image + rng.normal(size=self.image.shape)*.2
        self.image /= np.linalg.norm(self.image, axis=1, keepdims=True)
        self.text /= np.linalg.norm(self.text, axis=1, keepdims=True)

    def test_itq_matches_existing_baseline_and_objective(self):
        path = Path(__file__).resolve().parents[3]/'methods/baselines/clip/run_pilot.py'
        node = next(n for n in ast.parse(path.read_text(encoding='utf-8')).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'fit_itq')
        scope = dict(np=np)
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), scope)
        expected = scope['fit_itq'](np.r_[self.image, self.text], bits=8)
        model = ITQHash(8).fit(self.image, self.text)
        for actual, reference in zip([model.mean, model.pc, model.rotation, model.history['objectives']], expected):
            np.testing.assert_allclose(actual, reference, atol=1e-10)
        np.testing.assert_allclose(model.rotation.T @ model.rotation, np.eye(8), atol=1e-12)
        self.assertTrue(np.all(np.diff(model.history['objectives']) <= 1e-8))

    def test_agh_matches_dense_graph_eigenfunctions(self):
        model = AnchorGraphHash(8, anchors=20).fit(self.image, self.text)
        x = np.r_[self.image, self.text]
        # 独立按作者公式构造稠密参考图，只在这个很小的测试中使用样本×样本矩阵。
        distances = np.sum((x[:, None, :]-model.anchors[None, :, :])**2, axis=2)
        at = np.argsort(distances, axis=1, kind='stable')[:, :model.neighbors]
        d = np.take_along_axis(distances, at, axis=1)
        self.assertAlmostEqual(model.sigma, np.sqrt(d[:, -1]).mean())
        weights = np.exp(-d/model.sigma**2)
        weights /= weights.sum(1, keepdims=True)
        z = np.zeros_like(distances)
        np.put_along_axis(z, at, weights, axis=1)
        np.testing.assert_allclose(z, model.affinity(x), atol=1e-12)
        graph = (z/z.sum(0)) @ z.T
        embedding = z @ model.projection
        np.testing.assert_allclose(graph @ embedding, embedding*model.eigenvalues, atol=1e-10)
        np.testing.assert_allclose(embedding.T @ embedding, np.eye(8), atol=1e-10)
        np.testing.assert_allclose(embedding.sum(0), 0, atol=1e-10)
        np.testing.assert_array_equal(model.encode(x), np.where(embedding >= 0, 1, -1))

    def test_reload_order_batches_and_reproducibility(self):
        for cls, kwargs in [(ITQHash, {}), (AnchorGraphHash, dict(anchors=20))]:
            model = cls(8, **kwargs).fit(self.image, self.text)
            expected = model.encode(self.image)
            twin = cls(8, **kwargs).fit(self.image, self.text)
            np.testing.assert_array_equal(expected, twin.encode(self.image))
            with tempfile.TemporaryDirectory() as d:
                path = Path(d)/'encoder.npz'
                model.save(path)
                restored = cls.load(path)
                np.testing.assert_array_equal(expected, restored.encode(self.image))
                np.testing.assert_array_equal(expected[::-1], restored.encode(self.image[::-1]))
                np.testing.assert_array_equal(expected, np.concatenate([restored.encode(x[None]) for x in self.image]))
                with self.assertRaises(FileExistsError): model.save(path)
            self.assertTrue(np.isin(expected, [-1, 1]).all())
            self.assertTrue(np.all(np.any(expected != expected[0], axis=0)))

    def test_unsupported_dimensions_and_degenerate_input(self):
        with self.assertRaises(ValueError): ITQHash(32).fit(self.image, self.text)
        with self.assertRaises(ValueError): ITQHash(8).fit(np.ones((20,16)), np.ones((20,16)))
        with self.assertRaises(ValueError): AnchorGraphHash(20, anchors=20)
        with self.assertRaises(ValueError): AnchorGraphHash(8, anchors=20).fit(np.ones((20,16)), np.ones((20,16)))
        job = dict(method='MDVAE', dataset='mirflickr', fold=1, feature_dimension=64)
        self.assertEqual([x['bits'] for x in unsupported_jobs([job], ['itq','agh'], [64,128])], [128])

    def test_public_runner_and_metrics(self):
        labels = np.tile([[1,0], [0,1], [1,1]], (28,1))[:84]
        split = dict(query=np.arange(4), gallery=np.arange(4,84), seen_columns=[0], unseen_columns=[1])
        features = dict(query_image=self.image[:4], query_text=self.text[:4],
                        gallery_image=self.image, gallery_text=self.text)
        job = dict(method='synthetic', dataset='synthetic', fold=1, source='synthetic-only')
        fit = (self.image, self.text, split['gallery'])
        with tempfile.TemporaryDirectory() as d:
            args = SimpleNamespace(output=Path(d), seed=2024, pilot=True, manifest=Path(d)/'synthetic.json',
                                   device='cpu', itq_iterations=50, agh_anchors=20, agh_neighbors=2, agh_iterations=20)
            for encoder in ['itq','agh']:
                result = run_one(job, labels, split, features, fit, encoder, 8, args, {})
                self.assertTrue(result['complete'])
                self.assertTrue(result['shared_modal_mapping'])
                for direction in ['I2T','T2I']:
                    for group in ['seen_semantics','unseen_semantics','pure_unseen','mixed_unseen_semantics']:
                        self.assertTrue(0 <= result['directions'][direction][group]['map_all'] <= 1)
                saved = json.loads((args.output/f'synthetic_synthetic_fold1_{encoder}_8bit/results.json').read_text())
                self.assertEqual(saved['fit_config']['seed'], 2024)

    def test_custom_candidate_summary(self):
        records = [dict(method='MDVAE',dataset='mirflickr',fold=f,encoder=e,bits=8,
                        directions={d:{'unseen_semantics':{k:f*.1 for k in FIELDS}} for d in ['I2T','T2I']})
                   for e in ['itq','agh'] for f in [1,2,3]]
        kwargs = dict(methods=['MDVAE'], datasets=['mirflickr'], encoders=['itq','agh'], bits=[8])
        means = aggregate(records, **kwargs)
        self.assertEqual(len(means), 2)
        self.assertAlmostEqual(means[0]['directions']['I2T']['unseen_semantics']['map_all'], .2)
        with self.assertRaises(ValueError): aggregate(records[:-1], **kwargs)
        self.assertEqual(len(aggregate(records[:-1], allow_partial=True, **kwargs)), 1)


if __name__ == '__main__': unittest.main()
