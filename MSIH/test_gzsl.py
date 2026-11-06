"""小型 CPU 测试；不读取真实图片，不启动训练。"""
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from gzsl_data import FeatureDataset
from gzsl_metrics import average_precision, evaluate_direction
from main_gzsl import make_models, model_config


class MetricsTests(unittest.TestCase):
    def test_denominator_counts_relevant_outside_topk(self):
        ap, empty = average_precision([1, 0, 1], [0, 1], topk=2)
        self.assertEqual(ap, 0.5)
        self.assertFalse(empty)

    def test_zero_positive(self):
        self.assertEqual(average_precision([0, 0], [1, 0]), (0.0, True))

    def test_unified_gallery_mixed_semantics_and_ties(self):
        q = np.array([[1, 1], [1, 0], [0, 1]], dtype=np.float32)
        g = np.array([[1, 0], [0, 1], [0, 0]], dtype=np.float32)
        # 所有码相同：顺序必须维持全局行号顺序，不按语义另换检索库。
        result = evaluate_direction(np.ones((3, 2)), np.ones((3, 2)), q, g, [0], [1], topk=2)
        self.assertAlmostEqual(result["overall"]["map"], 5 / 6)
        self.assertEqual(result["seen_semantics"]["map"], 1.0)
        self.assertEqual(result["unseen_semantics"]["map"], 0.5)
        self.assertEqual(result["mixed"]["queries"], 1)
        self.assertEqual(result["pure_seen"]["queries"], 1)
        self.assertEqual(result["pure_unseen"]["queries"], 1)

    def test_no_query_group(self):
        result = evaluate_direction(np.ones((1, 2)), np.ones((1, 2)),
                                    np.array([[1, 0]]), np.array([[0, 1]]), [0], [1])
        self.assertIsNone(result["mixed"]["map"])
        self.assertEqual(result["overall"]["zero_positive_queries"], 1)


class DatasetTests(unittest.TestCase):
    def test_global_indices_and_label_alignment(self):
        labels = np.zeros((10, 2), dtype=np.float32)
        labels[7, 1] = 1
        with tempfile.TemporaryDirectory(prefix=".gzsl-test-", dir=Path(__file__).parent) as directory:
            root = Path(directory)
            (root / "features").mkdir()
            item = {"row_index": 7, "label": labels[7:8],
                    "image_attn": np.zeros((1, 144, 512), np.float32),
                    "text_attn": np.zeros((1, 96, 512), np.float32),
                    "image_feat": np.zeros((1, 512), np.float32),
                    "text_feat": np.zeros((1, 512), np.float32)}
            path = root / "features" / "00000007.npy"
            np.save(path, item)
            dataset = FeatureDataset(root, [7], labels)
            sample = dataset[0]
            self.assertEqual(sample[0].shape, (144, 512))
            self.assertEqual(sample[1].shape, (96, 512))
            self.assertEqual(sample[-1], 0)
            item["row_index"] = 0
            np.save(path, item)
            with self.assertRaisesRegex(ValueError, "row_index mismatch"):
                dataset[0]


class ModelTests(unittest.TestCase):
    def test_single_selected_head_cpu_forward_backward(self):
        torch.set_num_threads(2)
        cli = SimpleNamespace(bits=8, epochs=1, device="cpu")
        config = model_config("mirflickr", cli)
        masks = [torch.zeros(144), torch.zeros(96)]
        masks[0][0] = masks[1][0] = 1
        models = make_models(config, masks)
        for model, count in zip(models, (144, 96)):
            heads = torch.randn(2, count, 512)
            global_feat = torch.randn(2, 512)
            model.train()
            code, restored, _, _ = model(heads, global_feat, heads.flip(0))
            self.assertEqual(code.shape, (4, 8))
            (code.square().mean() + restored.square().mean()).backward()
            self.assertTrue(torch.isfinite(model.hash[0].weight.grad).all())
            model.eval()
            with torch.no_grad():
                code = model(heads, global_feat)[0]
            self.assertEqual(code.shape, (2, 8))


if __name__ == "__main__":
    unittest.main()
