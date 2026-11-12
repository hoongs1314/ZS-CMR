"""检查 any-unseen 划分与三个公共数据格式的衔接；测试数据完全人工构造。"""
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).with_name("make_gzsl_splits.py")
spec = importlib.util.spec_from_file_location("make_gzsl_splits", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class SplitTests(unittest.TestCase):
    def setUp(self):
        # 非连续全局行号，标签依次覆盖纯已见、纯未见、混合和多已见。
        patterns = np.asarray([[1, 0, 0], [0, 1, 0], [0, 0, 1],
                               [1, 0, 1], [0, 1, 1], [1, 1, 0]], dtype=np.uint8)
        self.labels = np.zeros((120, 3), dtype=np.uint8)
        self.eligible = np.arange(1, 120, 2)
        self.labels[self.eligible] = np.tile(patterns, (10, 1))

    def make(self, seed=17):
        return module.make_fold(self.labels, self.eligible, np.array([2]), 12, 5, seed)

    def test_training_contains_only_seen_and_query_disjoint(self):
        fold = self.make()
        self.assertEqual(len(fold["train"]), 12)
        self.assertFalse(self.labels[fold["train"], 2].any())
        self.assertEqual(len(np.intersect1d(fold["train"], fold["query"])), 0)
        self.assertTrue(np.isin(fold["train"], fold["gallery"]).all())

    def test_all_mixed_samples_retained_with_both_labels(self):
        fold = self.make()
        mixed = fold["pool_mixed"]
        np.testing.assert_array_equal(
            np.union1d(fold["query_mixed"], fold["gallery_mixed"]), mixed)
        self.assertTrue(self.labels[mixed, :2].any(axis=1).all())
        self.assertTrue(self.labels[mixed, 2].all())
        self.assertEqual(len(mixed), 20)

    def test_query_and_one_gallery_partition_every_eligible_global_row(self):
        fold = self.make()
        np.testing.assert_array_equal(
            np.union1d(fold["query"], fold["gallery"]), self.eligible)
        self.assertEqual(len(np.intersect1d(fold["query"], fold["gallery"])), 0)
        self.assertTrue((fold["query"] % 2 == 1).all())
        self.assertEqual(len(fold["query_seen_only"]), 5)
        self.assertEqual(len(fold["query_with_unseen"]), 5)
        np.testing.assert_array_equal(
            np.union1d(fold["query_unseen_only"], fold["query_mixed"]),
            fold["query_with_unseen"])

    def test_repeatable_seed_changes_actual_selection(self):
        a, b, c = self.make(), self.make(), self.make(18)
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
        self.assertFalse(np.array_equal(a["query"], c["query"]))

    def test_insufficient_pool_does_not_silently_reduce_budget(self):
        with self.assertRaisesRegex(ValueError, "纯已见"):
            module.make_fold(self.labels, self.eligible, np.array([2]), 40, 5, 1)
        with self.assertRaisesRegex(ValueError, "含未见类"):
            module.make_fold(self.labels, self.eligible[~(self.labels[self.eligible, :2].any(axis=1) & self.labels[self.eligible, 2].astype(bool))], np.array([2]), 1, 10, 1)

    def test_no_label_candidate_rejected(self):
        with self.assertRaisesRegex(ValueError, "没有任务类别"):
            module.make_fold(self.labels, np.arange(120), np.array([2]), 1, 1, 1)

    def test_mirflickr_group_mapping_preserves_dependencies_and_all_classes(self):
        names = sorted(sum((list(g) for g in module.MIRFLICKR_GROUPS), []), reverse=True)
        groups, strategy = module.category_groups("mirflickr", names)
        self.assertEqual(strategy, "mirflickr_fixed_24_v1")
        np.testing.assert_array_equal(np.sort(np.concatenate(groups)), np.arange(24))
        self.assertEqual([len(g) for g in groups], [8, 8, 8])
        membership = {names[j]: i for i, group in enumerate(groups) for j in group}
        for child, parent in (("bird", "animals"), ("baby", "people"), ("car", "transport"),
                              ("clouds", "sky"), ("flower", "plant_life"), ("tree", "plant_life"),
                              ("lake", "water"), ("river", "water"), ("sea", "water")):
            self.assertEqual(membership[child], membership[parent])

    def test_mirflickr_incomplete_categories_rejected(self):
        names = sum((list(g) for g in module.MIRFLICKR_GROUPS), [])
        with self.assertRaisesRegex(ValueError, "完整 24 类"):
            module.category_groups("mirflickr", names[:-1])

    def test_other_datasets_keep_alphabetical_grouping(self):
        names = [str(i) for i in range(21)]
        for dataset in ("coco", "nuswide"):
            groups, strategy = module.category_groups(dataset, names)
            self.assertEqual(strategy, "alphabetical_3fold_v1")
            for actual, expected in zip(groups, np.array_split(np.arange(21), 3)):
                np.testing.assert_array_equal(actual, expected)

    def test_seen_class_absent_in_candidate_pool_rejected(self):
        labels = np.tile(np.array([[1, 0, 0], [0, 1, 1], [0, 0, 1]], dtype=np.uint8), (10, 1))
        with self.assertRaisesRegex(ValueError, "候选池.*baby"):
            module.make_fold(labels, np.arange(30), np.array([2]), 5, 2, 2024,
                             ["other", "baby", "people"])

    def test_selected_training_must_cover_every_seen_class(self):
        labels = np.tile(np.eye(3, dtype=np.uint8), (10, 1))
        with self.assertRaisesRegex(ValueError, "训练抽样未覆盖"):
            module.make_fold(labels, np.arange(30), np.array([2]), 1, 2, 2024)

    def test_later_fold_failure_writes_no_partial_results(self):
        with tempfile.TemporaryDirectory() as temp:
            base, out = Path(temp) / "base", Path(temp) / "out"
            base.mkdir()
            # 第 1 折未见 A 时 B/C 均有训练候选；第 2 折未见 B 时 A 永远伴随 B。
            labels = np.tile(np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]], dtype=np.uint8), (10, 1))
            np.save(base / "labels.npy", labels)
            np.savez(base / "subsets.npz", labeled_with_text=np.arange(30))
            module.write_json(base / "metadata.json", {"dataset": "coco"})
            module.write_json(base / "report.json", {"status": "complete", "samples": 30})
            module.write_json(base / "categories.json", {
                "columns": [{"column": i, "name": name} for i, name in enumerate("ABC")]})
            (base / "samples.jsonl").write_text("".join(
                json.dumps({"row_index": i, "sample_id": str(i)}) + "\n" for i in range(30)),
                encoding="utf-8")
            result = subprocess.run([sys.executable, "-X", "utf8", "-B", str(SCRIPT),
                                     "--input", str(base), "--output", str(out),
                                     "--train-size", "10", "--queries-per-pool", "2"],
                                    capture_output=True, text=True, encoding="utf-8")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("第 2 折", result.stderr)
            self.assertIn("候选池", result.stderr)
            self.assertFalse(out.exists())

    def test_three_input_formats_and_saved_column_alignment(self):
        for dataset in ("coco", "nuswide", "mirflickr"):
            with self.subTest(dataset=dataset), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                base, out = root / "base", root / "split"
                base.mkdir()
                # 源列序故意不按字母排序；NUS 另有非任务类别。
                names = ["zebra", "apple", "moon"]
                task_count, count, train_size = 3, 60, 8
                if dataset == "nuswide":
                    names.append("other")
                elif dataset == "mirflickr":
                    names = sorted(sum((list(g) for g in module.MIRFLICKR_GROUPS), []), reverse=True)
                    task_count, count, train_size = 24, 720, 200
                y = np.zeros((count, len(names)), dtype=np.uint8)
                y[:, :task_count] = np.tile(np.eye(task_count, dtype=np.uint8), (count // task_count, 1))
                if dataset == "nuswide":
                    y[:, 3] = 1
                np.save(base / "labels.npy", y)
                subset = "common21_nonempty_1k" if dataset == "nuswide" else "labeled_with_text"
                # 排除首三行，验证不误用 all 或重新编号。
                np.savez(base / "subsets.npz", **{subset: np.arange(3, count), "all": np.arange(count)})
                cats = {"columns": [{"column": i, "name": name} for i, name in enumerate(names)]}
                if dataset == "nuswide":
                    cats["common21_columns"] = [0, 1, 2]
                for filename, data in (
                    ("metadata.json", {"dataset": dataset, "coco_year": 2017 if dataset == "coco" else None}),
                    ("report.json", {"status": "complete", "samples": count}),
                    ("categories.json", cats),
                ):
                    module.write_json(base / filename, data)
                (base / "samples.jsonl").write_text("".join(
                    json.dumps({"row_index": i, "sample_id": f"id{i}"}) + "\n"
                    for i in range(count)), encoding="utf-8")
                (base / "texts.jsonl").write_text("", encoding="utf-8")
                result = subprocess.run(
                    [sys.executable, "-B", str(SCRIPT), "--input", str(base),
                     "--output", str(out), "--train-size", str(train_size), "--queries-per-pool", "3"],
                    text=True, encoding="utf-8", capture_output=True,
                    env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"},
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                saved = np.load(out / "labels_task.npy")
                expected_columns = sorted(range(task_count), key=lambda i: names[i])
                np.testing.assert_array_equal(saved, y[:, expected_columns])
                if dataset == "mirflickr":
                    groups = module.read_json(out / "classes.json")["groups"]
                    self.assertEqual(groups, dict(zip("ABC", map(list, module.MIRFLICKR_GROUPS))))
                protocol = module.read_json(out / "protocol.json")
                self.assertEqual(protocol["input_subset"], subset)
                self.assertEqual(protocol["text_kind"], {
                    "coco": "caption", "nuswide": "tags_1k", "mirflickr": "tags"}[dataset])
                self.assertIn("texts.jsonl", protocol["sources_sha256"])
                for number in (1, 2, 3):
                    with np.load(out / f"fold_{number}.npz") as fold:
                        self.assertEqual(len(fold["query"]), 6)
                        self.assertEqual(len(fold["gallery"]), count - 9)
                        self.assertTrue((fold["eligible"] >= 3).all())
                        self.assertFalse(saved[fold["train"]][:, fold["unseen_columns"]].any())
                        self.assertTrue(saved[fold["train"]][:, fold["seen_columns"]].any(axis=0).all())
                # 已有输出不得覆盖。
                second = subprocess.run(
                    [sys.executable, "-B", str(SCRIPT), "--input", str(base),
                     "--output", str(out)], capture_output=True)
                self.assertNotEqual(second.returncode, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
