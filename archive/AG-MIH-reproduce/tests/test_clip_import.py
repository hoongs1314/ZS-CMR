import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from agmih.clip_import import CLIP_SHA, check_source, import_cached_text, text_vector
from agmih.gzsl_protocol import load_text_features, save_json


class ClipImportTests(unittest.TestCase):
    def fixture(self, root):
        source = root / 'cache'
        (source / 'features').mkdir(parents=True)
        rows = np.array([3, 9], dtype=np.int64)
        labels = np.zeros((10, 2), dtype=np.uint8)
        labels[3, 0], labels[9, 1] = 1, 1
        bundle = {'dataset': 'toy', 'split': {'eligible': rows}, 'labels': labels,
                  'base_sha256': {'samples.jsonl': 'base'},
                  'sha256': {'fold_1.npz': 'fold', 'report.json': 'report'},
                  'protocol': {'text_kind': 'caption'}}
        samples = {r: {'row_index': r, 'sample_id': f'image:{r}', 'image_path': f'{r}.jpg'} for r in (3, 9)}
        texts = {r: [{'text_id': f'{r}:a'}, {'text_id': f'{r}:b'}] for r in (3, 9)}
        meta = {'dataset': 'toy', 'weight_sha256': CLIP_SHA, 'base_sha256': bundle['base_sha256'],
                'split_sha256': {'fold_1.npz': 'fold'}, 'precision': 'float32',
                'global_features': 'raw CLIP encode outputs', 'text_kind': 'caption',
                'multiple_texts': 'mean of independently encoded records', 'eligible_count': 2}
        report = {'status': 'complete', 'selected': 2, 'eligible': 2, 'processed': 1, 'reused': 1}
        save_json(source / 'metadata.json', meta)
        save_json(source / 'report.json', report)
        records = {}
        for r in (3, 9):
            records[r] = {'row_index': r, 'sample_id': samples[r]['sample_id'],
                          'text_feat': np.arange(512, dtype=np.float32)[None, :] + r,
                          'label': labels[r:r + 1].astype(np.float32),
                          'text_ids': [f'{r}:a', f'{r}:b'], 'truncated_text_ids': [f'{r}:b']}
            np.save(source / 'features' / f'{r:08d}.npy', records[r])
        # 故意反转 manifest，必须以全局行号恢复，而非按文件排列猜测。
        (source / 'manifest.jsonl').write_text(''.join(json.dumps({'row_index': r,
            'sample_id': samples[r]['sample_id'], 'feature_path': f'features/{r:08d}.npy'}) + '\n'
            for r in (9, 3)), encoding='utf-8')
        return source, bundle, samples, texts, records, meta, report

    def test_roundtrip_exact_vectors_and_sparse_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, bundle, samples, texts, records, _, _ = self.fixture(root)
            result = import_cached_text(source, root / 'out', bundle, samples, texts)
            features, positions, meta = load_text_features(root / 'out', bundle, samples)
            self.assertTrue(np.array_equal(features, np.stack([records[r]['text_feat'][0] for r in (3, 9)])))
            self.assertEqual(positions.tolist(), [-1, -1, -1, 0, -1, -1, -1, -1, -1, 1])
            self.assertEqual((result['text_record_count'], result['truncated_records']), (4, 2))
            self.assertEqual(meta['text_dim'], 512)
            del features
            with self.assertRaises(FileExistsError):
                import_cached_text(source, root / 'out', bundle, samples, texts)

    def test_incomplete_source_and_wrong_split_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            _, bundle, _, _, _, meta, report = self.fixture(Path(temp))
            with self.assertRaisesRegex(ValueError, '完整'):
                check_source(meta, {**report, 'status': 'partial'}, bundle)
            with self.assertRaisesRegex(ValueError, '划分'):
                check_source({**meta, 'split_sha256': {}}, report, bundle)

    def test_label_and_caption_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            _, bundle, samples, texts, records, _, _ = self.fixture(Path(temp))
            with self.assertRaisesRegex(ValueError, '标签'):
                text_vector(records[3], samples[3], bundle['labels'][9], texts[3])
            with self.assertRaisesRegex(ValueError, '全部指定文本'):
                text_vector({**records[3], 'text_ids': ['3:a']}, samples[3], bundle['labels'][3], texts[3])

    def test_missing_manifest_row_never_creates_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, bundle, samples, texts, _, _, _ = self.fixture(root)
            (source / 'manifest.jsonl').write_text('', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '覆盖'):
                import_cached_text(source, root / 'out', bundle, samples, texts)
            self.assertFalse((root / 'out').exists())


if __name__ == '__main__':
    unittest.main()
