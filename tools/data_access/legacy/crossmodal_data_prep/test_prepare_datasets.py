"""最小数据契约测试，不依赖真实数据集。"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import prepare_datasets as prep


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def put(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.base = Path(self.temp.name)
        self.root = self.base / "raw"
        self.out = self.base / "result"
        self.out.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def coco_fixture(self, year=2014):
        cats = [{"id": i + 1, "name": f"class{i:02}"} for i in range(80)]
        for split, ids in ((f"train{year}", [9, 2]), (f"val{year}", [5])):
            images = [{"id": i, "file_name": f"{i}.jpg"} for i in ids]
            for im in images:
                put(self.root / split / im["file_name"], "image-placeholder")
            dump(self.root / "annotations" / f"captions_{split}.json", {
                "images": images,
                "annotations": [{"id": i * 10 + j, "image_id": i, "caption": f"text {i} {j}"}
                                for i in ids for j in [2, 1]],
            })
            dump(self.root / "annotations" / f"instances_{split}.json", {
                "images": images, "categories": cats,
                "annotations": [{"image_id": i, "category_id": 3} for i in ids if i != 9],
            })

    def nus_fixture(self):
        classes = prep.NUS21 + [f"unused{i:02}" for i in range(60)]
        put(self.root / "ConceptsList/Concepts81.txt", "\n".join(classes))
        names = ["actor/0001_11.jpg", "actor/0002_22.jpg", "lake/0003_33.jpg"]
        put(self.root / "ImageList/Imagelist.txt", "\n".join(s.replace("/", "\\") for s in names))
        put(self.root / "ImageList/TrainImagelist.txt", "\n".join(names[:2]))
        put(self.root / "ImageList/TestImagelist.txt", names[2])
        for name in classes:
            col = [1, 1, 0] if name == "sky" else ([0, 0, 1] if name == "unused00" else [0, 0, 0])
            put(self.root / f"Groundtruth/AllLabels/Labels_{name}.txt", "\n".join(map(str, col)))
        put(self.root / "NUS_WID_Tags/TagList1k.txt", "\n".join(f"tag{i}" for i in range(1000)))
        tags = np.zeros((3, 1000), dtype=np.uint8)
        tags[0, [3, 8]] = 1
        tags[2, 4] = 1
        put(self.root / "NUS_WID_Tags/AllTags1k.txt", "\n".join(" ".join(map(str, row)) for row in tags))
        put(self.root / "NUS_WID_Tags/All_Tags.txt", "11 raw alpha\n22\n33 beta\n")
        for name in names:
            put(self.root / "images" / Path(name).name, "image-placeholder")

    def test_coco_all_captions_and_stable_rows(self):
        self.coco_fixture()
        _, report = prep.coco(self.root, self.root, self.out)
        rows = [json.loads(s) for s in (self.out / "samples.jsonl").read_text().splitlines()]
        self.assertEqual([r["original_id"] for r in rows], [2, 5, 9])
        self.assertEqual(rows[0]["text_ids"], ["coco:caption:21", "coco:caption:22"])
        self.assertEqual(report["text_records"], 6)
        with np.load(self.out / "subsets.npz") as subsets:
            self.assertEqual(subsets["labeled"].tolist(), [0, 1])
            self.assertEqual(subsets["official_train2014"].tolist(), [0, 2])
        self.assertEqual(np.load(self.out / "labels.npy")[:, 2].tolist(), [1, 1, 0])

    def test_nus_independent_subsets_and_texts(self):
        self.nus_fixture()
        subprocess.run([
            sys.executable, "-X", "utf8", "-B", str(Path(prep.__file__)), "nuswide",
            "--input", str(self.root), "--output", str(self.out),
        ], check=True, capture_output=True)
        metadata = json.loads((self.out / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(Path(metadata["image_root"]), self.root.resolve() / "images")
        with np.load(self.out / "subsets.npz") as subsets:
            self.assertEqual(subsets["common21"].tolist(), [0, 1])
            self.assertEqual(subsets["common21_nonempty_1k"].tolist(), [0])
            self.assertEqual(subsets["empty_raw_tags"].tolist(), [1])
        texts = [json.loads(s) for s in (self.out / "texts.jsonl").read_text().splitlines()]
        self.assertEqual(texts[1]["text"], "tag3 tag8")
        self.assertEqual(texts[2]["text"], "")
        self.assertEqual(np.load(self.out / "labels.npy").shape, (3, 81))

    def test_nus_rejects_misaligned_raw_tags(self):
        self.nus_fixture()
        put(self.root / "NUS_WID_Tags/All_Tags.txt", "99 wrong\n22\n33 beta\n")
        with self.assertRaisesRegex(ValueError, "ID 不匹配"):
            prep.nuswide(self.root, self.root / "images", self.out)

    def test_coco2017_cli_records_year(self):
        self.coco_fixture(year=2017)
        subprocess.run([
            sys.executable, "-X", "utf8", "-B", str(Path(prep.__file__)), "coco",
            "--input", str(self.root), "--output", str(self.out),
        ], check=True, capture_output=True)
        metadata = json.loads((self.out / "metadata.json").read_text(encoding="utf-8"))
        report = json.loads((self.out / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["coco_year"], 2017)
        self.assertEqual(report["coco_year"], 2017)
        with np.load(self.out / "subsets.npz") as subsets:
            self.assertEqual(subsets["official_train2017"].tolist(), [0, 2])
        rows = [json.loads(line) for line in (self.out / "samples.jsonl").read_text().splitlines()]
        self.assertEqual(rows[0]["image_path"], "train2017/2.jpg")

    def test_nus_server_flickr_layout(self):
        self.nus_fixture()
        # 构造截图中的根目录 Concepts81.txt 和 Flickr 分类子目录。
        (self.root / "ConceptsList/Concepts81.txt").rename(self.root / "Concepts81.txt")
        (self.root / "images").rename(self.root / "Flickr")
        names = ["actor/0001_11.jpg", "actor/0002_22.jpg", "lake/0003_33.jpg"]
        for name in names:
            target = self.root / "Flickr" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            (self.root / "Flickr" / Path(name).name).rename(target)
        subprocess.run([
            sys.executable, "-X", "utf8", "-B", str(Path(prep.__file__)), "nuswide",
            "--input", str(self.root), "--output", str(self.out),
        ], check=True, capture_output=True)
        metadata = json.loads((self.out / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(Path(metadata["image_root"]), self.root / "Flickr")
        self.assertIn("Concepts81.txt", [v["path"] for v in metadata["sources"]])
        rows = [json.loads(line) for line in (self.out / "samples.jsonl").read_text().splitlines()]
        self.assertEqual(rows[0]["image_path"], names[0])
        with np.load(self.out / "subsets.npz") as subsets:
            self.assertEqual(subsets["common21_nonempty_1k"].tolist(), [0])

    def test_coco_incomplete_annotations_rejected(self):
        self.coco_fixture(year=2017)
        (self.root / "annotations/instances_val2017.json").rename(
            self.root / "annotations/instances_val2017.unavailable")
        with self.assertRaisesRegex(ValueError, "完整"):
            prep.coco_year(self.root)

    def mir_fixture(self, with_raw=True):
        for i in range(1, 13):
            put(self.root / f"mirflickr/im{i}.jpg", "image-placeholder")
            put(self.root / f"mirflickr/meta/tags/tags{i}.txt", "tagone\ntag two\n" if i != 3 else "")
            if with_raw:
                put(self.root / f"mirflickr/meta/tags_raw/tags{i}.txt", "Tag One\nTag Two\n")
        folder = self.root / "mirflickr25k_annotations_v080"
        for name in prep.MIR_CONCEPTS:
            put(folder / f"{name}.txt", "1\n2\n" if name == "baby" else "3\n" if name == "sky" else "")
        for name in prep.MIR_RELEVANT:
            put(folder / f"{name}_r1.txt", "2\n" if name == "baby" else "")

    def run_mir_cli(self):
        from unittest.mock import patch
        with patch.object(prep, "MIR_IMAGE_COUNT", 12), patch.object(sys, "argv", [
                "prepare_datasets.py", "mirflickr", "--input", str(self.root),
                "--output", str(self.out)]):
            prep.main()

    def test_mir_cli_pairing_and_separate_relevance(self):
        self.mir_fixture()
        self.run_mir_cli()
        samples = [json.loads(s) for s in (self.out / "samples.jsonl").read_text().splitlines()]
        self.assertEqual([s["original_id"] for s in samples], list(range(1, 13)))
        texts = [json.loads(s) for s in (self.out / "texts.jsonl").read_text().splitlines()]
        self.assertEqual(texts[0]["tags"], ["tagone", "tag two"])
        self.assertEqual(texts[1]["tags"], ["Tag One", "Tag Two"])
        self.assertEqual(texts[0]["sample_id"], samples[0]["sample_id"])
        labels = np.load(self.out / "labels.npy")
        relevant = np.load(self.out / "labels_relevant.npy")
        self.assertEqual(labels.shape, (12, 24))
        self.assertEqual(relevant.shape, (12, 14))
        self.assertEqual(labels[:3, prep.MIR_CONCEPTS.index("baby")].tolist(), [1, 1, 0])
        self.assertEqual(relevant[:3, prep.MIR_RELEVANT.index("baby")].tolist(), [0, 1, 0])
        with np.load(self.out / "subsets.npz") as subsets:
            self.assertEqual(subsets["labeled_with_text"].tolist(), [0, 1])
            self.assertEqual(subsets["no_text"].tolist(), [2])
        metadata = json.loads((self.out / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["row_order"], "ascending numeric MIRFlickr image ID")
        self.assertEqual(Path(metadata["image_root"]), self.root / "mirflickr")

    def test_mir_without_optional_raw_tags(self):
        self.mir_fixture(with_raw=False)
        self.run_mir_cli()
        report = json.loads((self.out / "report.json").read_text())
        self.assertFalse(report["raw_tags_available"])
        self.assertEqual(report["text_records"], 12)

    def test_mir_missing_tag_file_rejected(self):
        self.mir_fixture()
        tag = self.root / "mirflickr/meta/tags/tags2.txt"
        tag.rename(tag.with_suffix(".unavailable"))
        with self.assertRaises(FileNotFoundError):
            self.run_mir_cli()
        self.assertFalse((self.out / "report.json").exists())

    def test_mir_out_of_range_annotation_rejected(self):
        self.mir_fixture()
        put(self.root / "mirflickr25k_annotations_v080/baby.txt", "13\n")
        with self.assertRaisesRegex(ValueError, "越界"):
            self.run_mir_cli()

    def test_mir_screenshot_filename_without_relevant(self):
        self.mir_fixture()
        folder = self.root / "mirflickr25k_annotations_v080"
        (folder / "flower.txt").rename(folder / "flowertxt")
        for name in prep.MIR_RELEVANT:
            (folder / f"{name}_r1.txt").rename(folder / f"{name}_r1.unavailable")
        self.run_mir_cli()
        self.assertFalse((self.out / "labels_relevant.npy").exists())
        report = json.loads((self.out / "report.json").read_text())
        self.assertIsNone(report["relevant_label_shape"])
        self.assertEqual(report["missing_relevant_classes"], prep.MIR_RELEVANT)
        categories = json.loads((self.out / "categories.json").read_text())
        self.assertEqual(categories["columns"][prep.MIR_CONCEPTS.index("flower")]["source_file"], "flowertxt")
        self.assertEqual(categories["relevant_columns"], [])
        with np.load(self.out / "subsets.npz") as subsets:
            self.assertNotIn("relevant_labeled", subsets.files)
            self.assertEqual(subsets["labeled_with_text"].tolist(), [0, 1])

    def test_mir_partial_relevant_has_only_available_columns(self):
        self.mir_fixture()
        folder = self.root / "mirflickr25k_annotations_v080"
        for name in prep.MIR_RELEVANT:
            if name != "baby":
                (folder / f"{name}_r1.txt").rename(folder / f"{name}_r1.unavailable")
        self.run_mir_cli()
        relevant = np.load(self.out / "labels_relevant.npy")
        self.assertEqual(relevant.shape, (12, 1))
        self.assertEqual(relevant[:3, 0].tolist(), [0, 1, 0])
        categories = json.loads((self.out / "categories.json").read_text())
        self.assertEqual([c["name"] for c in categories["relevant_columns"]], ["baby"])

    def test_existing_output_is_preserved(self):
        self.coco_fixture()
        sentinel = self.out / "user.txt"
        sentinel.write_text("keep")
        run = subprocess.run([
            sys.executable, "-B", str(Path(prep.__file__)), "coco",
            "--input", str(self.root), "--output", str(self.out),
        ], capture_output=True)
        self.assertNotEqual(run.returncode, 0)
        self.assertEqual(sentinel.read_text(), "keep")


if __name__ == "__main__":
    unittest.main()
