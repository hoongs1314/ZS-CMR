"""数据与指标的确定性检查；不导入 torch，不训练或评价神经网络。"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from agmih.gzsl_attributes import fit_attributes, class_prototypes
from agmih.gzsl_metrics import average_precision, evaluate_direction
from agmih.gzsl_protocol import load_protocol, FIXED_FILES
from summarize_gzsl import summarize


class MetricsTests(unittest.TestCase):
    def test_ap_denominator_uses_full_gallery(self):
        ap, empty = average_precision([1, 0, 1, 1], np.arange(4), 2)
        self.assertEqual(ap, 0.5)
        self.assertFalse(empty)
        self.assertEqual(average_precision([0, 0], np.arange(2), 50), (0.0, True))
        self.assertAlmostEqual(average_precision([1, 0, 1], np.arange(3), 0)[0], (1 + 2/3)/2)

    def test_mixed_queries_use_same_ranking_for_both_semantics(self):
        ql = np.array([[1, 0], [0, 1], [1, 1]])
        gl = np.array([[1, 0], [0, 1], [1, 1]])
        q, g = np.ones((3, 2)), np.ones((3, 2))
        result, rank = evaluate_direction(q, g, ql, gl, [0], [1], topk=2)
        np.testing.assert_array_equal(rank[:, :3], [[0, 1, 2]]*3)
        self.assertEqual(result["seen_semantics"]["queries"], 2)
        self.assertEqual(result["unseen_semantics"]["queries"], 2)
        self.assertEqual(result["mixed"]["queries"], 1)
        self.assertEqual(result["seen_semantics"]["map"], 0.5)
        self.assertEqual(result["unseen_semantics"]["map"], 0.25)

    def test_domain_restricts_candidates_and_denominator(self):
        ql = np.array([[1, 0], [0, 1], [1, 1]])
        gl = np.array([[1, 0], [0, 1], [1, 1]])
        result, rank = evaluate_direction(np.ones((3, 2)), np.ones((3, 2)), ql, gl, [0], [1], mode="domain")
        self.assertEqual(result["overall"]["map"], 1.0)
        self.assertEqual(rank[0, 0], 0)
        np.testing.assert_array_equal(rank[1, :2], [1, 2])
        self.assertNotIn("seen_semantics", result)

    def test_hamming_sum_both_directions_without_global_sign(self):
        regions = np.array([[[1, 1], [-1, 1]], [[-1, -1], [-1, 1]]])
        text = np.array([[1, -1], [-1, 1], [1, 1]])
        brute = (regions[:, :, None, :] != text[None, None]).sum((1, 3))
        formula = (regions.shape[1] * regions.shape[2] - regions.sum(1) @ text.T) / 2
        np.testing.assert_array_equal(brute, formula)
        np.testing.assert_array_equal(formula.T, (4 - text @ regions.sum(1).T)/2)


class AttributesTests(unittest.TestCase):
    def test_vocabulary_uses_training_rows_only(self):
        texts = {4: [{"text": "red furry"}], 8: [{"text": "blue furry"}],
                 12: [{"text": "heldoutsecret red"}, {"text": "secondcaption"}]}
        attributes, meta = fit_attributes(texts, [4, 8], 8, 1, 1.0)
        self.assertNotIn("heldoutsecret", meta["vocabulary"])
        self.assertNotIn("secondcaption", meta["vocabulary"])
        self.assertEqual(meta["fit_rows"], [4, 8])
        self.assertEqual(attributes.shape, (2, 3))

    def test_all_captions_contribute_to_proxy(self):
        texts = {0: [{"text": "red"}, {"text": "furry"}], 1: [{"text": "blue"}]}
        attributes, meta = fit_attributes(texts, [0, 1], 8, 1, 1.0)
        self.assertEqual(attributes[0, meta["vocabulary"].index("furry")], 1)

    def test_multilabel_class_prototype(self):
        attrs = np.array([[1., 0.], [0., 1.]])
        proto, text = class_prototypes(attrs, attrs, np.array([[1, 1], [1, 0]]))
        np.testing.assert_array_equal(proto, [[0.5, 0.5], [1., 0.]])
        np.testing.assert_array_equal(text, proto)


class ProtocolTests(unittest.TestCase):
    def test_changed_fixed_files_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in FIXED_FILES:
                (root / name).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_protocol("nuswide", root, 1)


class SummaryTests(unittest.TestCase):
    def test_equal_fold_mean_and_protocol_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = []
            for fold, value in enumerate((0.2, 0.4, 0.9), start=1):
                report = {"signature": {"fold": fold, "dataset": "mirflickr", "split_sha256": {},
                           "feature_signature": {}, "requested_config": {}, "training_seed": 7,
                           "adaptation": "test"}, "evaluation": {"mode": "unified", "topk": 50},
                           "results": {d: {"overall": {"map": value, "queries": 4000}} for d in ("I2T", "T2I")}}
                path = root / f"fold{fold}.json"
                path.write_text(json.dumps(report), encoding="utf-8")
                paths.append(path)
            self.assertAlmostEqual(summarize(paths)["three_fold_mean"]["I2T"]["overall"], 0.5)
            report["evaluation"]["mode"] = "domain"
            paths[-1].write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "评价协议"):
                summarize(paths)


if __name__ == "__main__":
    unittest.main()
