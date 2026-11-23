"""覆盖两条量化路径的训练梯度、硬编码和评分输入往返。"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from tools.experiments.posthoc.features import unpack
from tools.quantization import ProductQuantizer
from .quantization import DeepITQPQ
from .scoring import score


class QuantizationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        rng = np.random.default_rng(17)
        cls.features = {}
        for mod in ("image", "text"):
            x = rng.normal(size=(360, 512)).astype(np.float32)
            cls.features[mod] = x / np.linalg.norm(x, axis=1, keepdims=True)
        cls.head = DeepITQPQ(32)
        cls.head.calibrate(*(cls.features[m][:300] for m in ("image", "text")), seed=2024)

    def test_hard_forward_has_gradients_and_shared_orthogonal_geometry(self):
        h = self.head
        x = torch.from_numpy(self.features["image"][300:308]).requires_grad_()
        z = h(x)
        binary = h.binary(z)
        self.assertTrue(torch.equal(binary, torch.where(z >= 0, 1., -1.)))
        self.assertEqual(h.binary(torch.zeros(1)).item(), 1.)
        grads = torch.autograd.grad(binary[:, 0].mean(), (x, h.rotation), retain_graph=True)
        q = h.quantize(z)
        grads += torch.autograd.grad((q - z).square().mean(), (x, h.books, h.rotation))
        self.assertTrue(all(g.isfinite().all() and g.abs().any() for g in grads))
        with torch.no_grad():
            restored = DeepITQPQ(32)
            restored.load_state_dict(h.state_dict())
            self.assertTrue(torch.equal(z, restored(x)))
            restored.rotation[2, 3] = .4
            centered = torch.nn.functional.normalize(x) - h.mean
            self.assertTrue(torch.allclose(restored(x).norm(dim=1),
                            (centered @ h.pca).norm(dim=1) * h.scale, atol=1e-5))

    def test_stored_codes_match_both_model_outputs(self):
        rows = np.arange(300, 360)
        query, gallery = rows[:8], rows[8:]
        labels = np.eye(4, dtype=np.float32)[np.arange(360) % 4]
        labels[::5, 1] = 1
        features = {m: v[rows] for m, v in self.features.items()}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            score(self.head, features, rows, query, gallery, labels, [0, 1], [2, 3], "cpu",
                  path / "adc", check=gallery[:2], train=gallery[2:4], hamming_out=path / "hamming")
            pq = ProductQuantizer(4)
            pq.codebooks = np.load(path / "adc" / "learned_books.npy")
            with np.load(path / "adc" / "I2T_inputs.npz") as adc, np.load(path / "hamming" / "codes_packed.npz") as ham:
                with torch.no_grad():
                    q = self.head(torch.from_numpy(self.features["image"][query]))
                    g = self.head(torch.from_numpy(self.features["text"][gallery]))
                    hard = self.head.quantize(g).numpy()
                np.testing.assert_array_equal(adc["gallery_rows"], gallery)
                np.testing.assert_array_equal(unpack(ham["gallery_text"], 32), self.head.binary(g).numpy())
                np.testing.assert_array_equal(unpack(ham["query_image"], 32), self.head.binary(q).numpy())
                np.testing.assert_allclose(pq.decode(adc["codes"]), hard, atol=1e-6)
                exact = ((q.numpy().astype(np.float64)[:, None] - hard[None]) ** 2).sum(-1)
                np.testing.assert_allclose(pq.adc(adc["query"], adc["codes"]), exact, atol=1e-5)
            for rep in ("adc", "hamming"):
                self.assertTrue((path / rep / "supplement" / "results.json").is_file())
