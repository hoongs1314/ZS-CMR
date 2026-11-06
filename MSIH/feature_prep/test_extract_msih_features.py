"""数值与接口测试；无需 GPU，--checkpoint 可追加官方权重测试。"""
import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from vendor_clip.model import CLIP
from extract_msih_features import (
    HeadExtractor, head_contributions, project_heads, tokenize, preprocess_image,
    check_record, prepare_inputs, sha256, write_json, load_encoder, WEIGHT_SHA,
)
from feature_dataset import MSIHFeatureDataset
from vendor_clip.simple_tokenizer import SimpleTokenizer

torch.set_num_threads(4)
RESULTS = {}


class FeatureTests(unittest.TestCase):
    def test_heads_sum_to_native_attention(self):
        torch.manual_seed(11)
        for causal in (False, True):
            layer = torch.nn.MultiheadAttention(32, 4).eval()
            layer._feature_causal = causal
            x = torch.randn(7, 3, 32)
            positions = torch.tensor([2, 4, 6]) if causal else torch.zeros(3, dtype=torch.long)
            mask = torch.triu(torch.full((7, 7), float("-inf")), 1) if causal else None
            with torch.no_grad():
                expected = layer(x, x, x, attn_mask=mask, need_weights=False)[0]
                expected = expected[positions, torch.arange(3)]
                actual = head_contributions(layer, x, positions).sum(1)
            error = (actual - expected).abs().max().item()
            RESULTS["head_sum_error_" + str(causal)] = error
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)

    def test_linear_projection_reconstructs_global_with_all_residuals(self):
        torch.manual_seed(19)
        b, layers, heads, width, dim = 2, 3, 4, 16, 8
        parts = [torch.randn(b, heads, width) for _ in range(layers)]
        mlps_and_initial = torch.randn(b, layers + 1, width)
        residual = torch.stack(parts, 1).sum((1, 2)) + mlps_and_initial.sum(1)
        ln = torch.nn.LayerNorm(width)
        with torch.no_grad():
            ln.bias.copy_(torch.randn(width))
            ln.weight.copy_(torch.randn(width))
        projection = torch.randn(width, dim)
        feature = ln(residual) @ projection
        lengths = torch.tensor([7., 9.])
        output = project_heads(parts, residual, ln, projection, feature, lengths)
        mean = residual.mean(-1, keepdim=True)
        std = (residual.var(-1, unbiased=False, keepdim=True) + ln.eps).sqrt()
        k = 2 * layers + 1
        rest = ((mlps_and_initial - mean[:, None] / k) * ln.weight /
                std[:, None] + ln.bias / k) @ projection
        rest = rest / feature.norm(dim=-1)[:, None, None]
        reconstructed = (output * lengths[:, None, None]).sum(1) + rest.sum(1)
        torch.testing.assert_close(reconstructed, torch.nn.functional.normalize(feature, dim=-1),
                                   atol=2e-6, rtol=2e-5)

    def test_text_padding_does_not_change_eot_features(self):
        torch.manual_seed(23)
        model = CLIP(embed_dim=32, image_resolution=16, vision_layers=2,
                     vision_width=64, vision_patch_size=8, context_length=8,
                     vocab_size=100, transformer_width=64, transformer_heads=4,
                     transformer_layers=2).float().eval()
        original = torch.tensor([[98, 4, 5, 99, 0, 0, 0, 0]])
        changed = torch.tensor([[98, 4, 5, 99, 6, 7, 8, 9]])
        with torch.no_grad():
            native = model.encode_text(original)
        extractor = HeadExtractor(model)
        heads, features = extractor.texts(original)
        heads_changed, features_changed = extractor.texts(changed)
        torch.testing.assert_close(features, native)
        torch.testing.assert_close(features_changed, features)
        torch.testing.assert_close(heads_changed, heads)
        extractor.close()

    def test_tokenizer_truncation_and_image_decode(self):
        tokenizer = SimpleTokenizer()
        tokens, flags = tokenize(["a dog", "dog " * 200], tokenizer)
        self.assertEqual(tokens.shape, (2, 77))
        self.assertEqual(flags, [False, True])
        self.assertEqual(int(tokens[1, -1]), tokenizer.encoder["<|endoftext|>"])
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
            p = Path(d) / "wide.png"
            Image.new("RGB", (301, 137), (100, 120, 140)).save(p)
            image = preprocess_image(p)
            self.assertEqual(tuple(image.shape), (3, 224, 224))
            self.assertTrue(torch.isfinite(image).all())

    def test_all_three_input_contracts_and_global_row_mapping(self):
        for dataset, kind, classes in [("mirflickr", "tags", 24),
                                        ("nuswide", "tags_1k", 21),
                                        ("coco", "caption", 80)]:
            with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
                root = Path(d)
                base, split, out = root / "base", root / "split", root / "output"
                base.mkdir(); split.mkdir(); out.mkdir()
                rows = np.array([1, 3, 5])
                labels = np.zeros((6, classes), np.uint8)
                labels[rows, 0] = 1
                samples, texts = [], []
                for row in range(6):
                    sid = f"{dataset}:{row}"
                    records = [{"text_id": sid + (":tags_1k" if dataset == "nuswide" else f":{j}"), "sample_id": sid,
                                "kind": kind, "text": f"image {row} description {j}"}
                               for j in range(2 if dataset == "coco" else 1)]
                    samples.append({"row_index": row, "sample_id": sid, "image_path": f"{row}.jpg",
                                    "text_ids": [t["text_id"] for t in records]})
                    texts.extend(records)
                for name, records in [("samples.jsonl", samples), ("texts.jsonl", texts)]:
                    (base / name).write_text("".join(json.dumps(t) + "\n" for t in records), encoding="utf-8")
                write_json(base / "metadata.json", {"dataset": dataset, "image_root": str(base)})
                np.save(base / "labels.npy", labels)
                np.save(split / "labels_task.npy", labels)
                np.savez(base / "subsets.npz", test=rows)
                write_json(split / "classes.json", {"columns": [{"source_column": i} for i in range(classes)]})
                if dataset == "nuswide":
                    write_json(base / "tag_vocabulary.json", [f"tag{i}" for i in range(1000)])
                    tag_matrix = np.zeros((6, 1000), np.uint8)
                    tag_matrix[:, 0] = 1
                    np.save(base / "tags_1k.npy", tag_matrix)
                protocol = {"dataset": dataset, "text_kind": kind, "input_subset": "test",
                            "sources_sha256": {p.name: sha256(p) for p in base.iterdir()}}
                write_json(split / "protocol.json", protocol)
                for fold in range(1, 4):
                    np.savez(split / f"fold_{fold}.npz", eligible=rows, train=rows[:1],
                             query=rows[1:2], gallery=rows[[0, 2]], unseen_columns=np.array([1]))
                result = prepare_inputs(base, split)
                self.assertEqual(len(result[4][f"{dataset}:1"]), 2 if dataset == "coco" else 1)
                (out / "features").mkdir(); (out / "splits").mkdir()
                np.savez(out / "splits" / "fold_1.npz", train=rows[[2, 0]])
                write_json(out / "report.json", {"status": "complete"})
                for row in rows:
                    data = {"image_attn": np.full((1, 144, 512), row, np.float32),
                            "text_attn": np.full((1, 96, 512), row, np.float32),
                            "image_feat": np.full((1, 512), row, np.float32),
                            "text_feat": np.full((1, 512), row, np.float32),
                            "label": labels[row:row + 1].astype(np.float32),
                            "row_index": int(row), "sample_id": f"{dataset}:{row}"}
                    check_record(data, samples[row], labels[row])
                    np.save(out / "features" / f"{row:08d}.npy", data)
                ds = MSIHFeatureDataset(out)
                self.assertEqual(float(ds[0][0][0, 0]), 5)
                self.assertEqual(float(ds[1][0][0, 0]), 1)
                self.assertEqual(ds[0][-1], 0)
                RESULTS[dataset + "_interface"] = "passed"
                del result


def pretrained_test(checkpoint):
    if sha256(checkpoint) != WEIGHT_SHA:
        raise ValueError("官方权重 SHA256 不符")
    model = load_encoder(checkpoint, "cpu")
    tokenizer = SimpleTokenizer()
    torch.manual_seed(41)
    # 合成输入仅用于数值自检，不作为研究数据或交付特征。
    images = torch.randn(2, 3, 224, 224)
    tokens, _ = tokenize(["a photo of a dog", "two people standing next to a red car"], tokenizer)
    with torch.inference_mode():
        native_image = model.encode_image(images)
        native_text = model.encode_text(tokens)
    extractor = HeadExtractor(model)
    ih, image_feat = extractor.images(images)
    th, text_feat = extractor.texts(tokens)
    torch.testing.assert_close(image_feat, native_image, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(text_feat, native_text, atol=1e-6, rtol=1e-5)
    assert ih.shape == (2, 144, 512) and th.shape == (2, 96, 512)
    assert torch.isfinite(ih).all() and torch.isfinite(th).all()
    ih1, _ = extractor.images(images[:1])
    th1, _ = extractor.texts(tokens[:1])
    torch.testing.assert_close(ih[:1], ih1, atol=2e-6, rtol=2e-4)
    torch.testing.assert_close(th[:1], th1, atol=2e-6, rtol=2e-4)
    assert not torch.allclose(ih[0], ih[1])
    assert not torch.allclose(th[0], th[1])
    extractor.close()
    RESULTS["pretrained"] = {
        "weight_sha256": WEIGHT_SHA, "image_heads": list(ih.shape),
        "text_heads": list(th.shape),
        "native_image_max_error": float((image_feat - native_image).abs().max()),
        "native_text_max_error": float((text_feat - native_text).abs().max()),
        "batch_image_head_max_error": float((ih[:1] - ih1).abs().max()),
        "batch_text_head_max_error": float((th[:1] - th1).abs().max()),
        "input": "synthetic pixels, real text; actual official pretrained weights",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(FeatureTests))
    if not result.wasSuccessful():
        sys.exit(1)
    if args.checkpoint:
        pretrained_test(args.checkpoint)
    RESULTS["status"] = "passed"
    RESULTS["torch"] = torch.__version__
    print(json.dumps(RESULTS, ensure_ascii=False, indent=2))
    if args.report:
        write_json(args.report, RESULTS)
