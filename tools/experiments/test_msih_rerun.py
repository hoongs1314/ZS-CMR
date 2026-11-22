"""清理范围与默认不执行的必要验证；只操作临时合成文件。"""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tools.experiments import msih_rerun as runner


class CleanupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.heads = self.root / 'features/mirflickr_clip_heads'
        self.features = self.heads / 'features'
        self.features.mkdir(parents=True)
        for row in (2, 7):
            (self.features / f'{row:08d}.npy').write_bytes(b'row')
        (self.heads / 'metadata.json').write_text('{}')
        self.batch = self.root / 'run'
        self.batch.mkdir()
        (self.batch / 'summary.json').write_text('{"complete": true}')
        self.patches = [
            patch.object(runner, 'dataset_paths', return_value=dict(heads=self.heads, splits=self.root / 'splits')),
            patch.object(runner, 'settings', return_value=dict(data=self.root)),
            patch.object(runner, 'fixed_split', return_value=(None, dict(eligible=np.array([2, 7])))),
        ]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)

    def test_only_expected_cache_removed(self):
        runner.cleanup_heads('mirflickr', self.batch)
        self.assertFalse(self.features.exists())
        self.assertTrue((self.heads / 'metadata.json').exists())
        record = json.loads((self.batch / 'cleanup.json').read_text())
        self.assertEqual((record['status'], record['deleted_files'], record['deleted_bytes']), ('complete', 2, 6))

    def test_extra_file_blocks_all_deletion(self):
        (self.features / 'keep.txt').write_text('user')
        with self.assertRaises(ValueError):
            runner.cleanup_heads('mirflickr', self.batch)
        self.assertEqual(len(list(self.features.iterdir())), 3)

    def test_missing_file_blocks_deletion(self):
        (self.features / '00000002.npy').unlink()
        with self.assertRaises(ValueError):
            runner.cleanup_heads('mirflickr', self.batch)
        self.assertTrue((self.features / '00000007.npy').exists())

    def test_symlink_blocks_deletion(self):
        external = self.root / 'external'
        external.write_text('keep')
        (self.features / '00000002.npy').unlink()
        try:
            (self.features / '00000002.npy').symlink_to(external)
        except OSError:
            self.skipTest('此平台不允许创建符号链接')
        with self.assertRaises(ValueError):
            runner.cleanup_heads('mirflickr', self.batch)
        self.assertEqual(external.read_text(), 'keep')


class PlanTests(unittest.TestCase):
    def test_plan_never_starts_jobs(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'new'
            with patch('sys.argv', ['msih_rerun', '--output', str(output), '--cleanup-heads']),                     patch.object(runner.subprocess, 'run') as run, contextlib.redirect_stdout(io.StringIO()) as stream:
                runner.main()
            run.assert_not_called()
            self.assertFalse(output.exists())
            self.assertEqual(json.loads(stream.getvalue())['runs'], 45)

    def test_failed_batch_prevents_cleanup(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'new'
            with patch('sys.argv', ['msih_rerun', '--output', str(output), '--datasets', 'mirflickr',
                                    '--execute', '--cleanup-heads']),                     patch.object(runner, 'settings', return_value=dict(root=Path(folder))),                     patch.object(runner.subprocess, 'run', side_effect=RuntimeError('failed')),                     patch.object(runner, 'cleanup_heads') as cleanup:
                with self.assertRaises(RuntimeError):
                    runner.main()
                cleanup.assert_not_called()



class SchemaTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.batch = self.root / 'batch'
        self.batch.mkdir()
        self.splits = self.root / 'splits'
        self.splits.mkdir()
        self.heads = self.root / 'heads'
        self.heads.mkdir()
        runner.write_json(self.heads / 'metadata.json', {})
        self.global_folder = self.root / 'global'
        self.global_folder.mkdir()
        self.split = dict(query=np.arange(4), gallery=np.arange(4, 8), eligible=np.arange(8))
        self.labels = np.ones((8, 2), dtype=np.uint8)
        for name, values in [('row_indices', np.arange(8)), ('labels', self.labels),
                             ('image', np.ones((8, 512))), ('text', np.ones((8, 512)))]:
            np.save(self.global_folder / (name + '.npy'), values)
        runner.write_json(self.global_folder / 'report.json', dict(status='complete', dataset='mirflickr',
            source_metadata_sha256=runner.sha(self.heads / 'metadata.json'),
            output_sha256={p.name: runner.sha(p) for p in self.global_folder.iterdir()}))
        patches = [
            patch.object(runner, 'dataset_paths', return_value=dict(
                splits=self.splits, heads=self.heads, global_features=self.global_folder)),
            patch.object(runner, 'fixed_split', return_value=(self.labels, self.split)),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def build_batch(self):
        import torch
        runner.write_json(self.batch / 'complete.json', dict(complete=True, count=15))
        for fold in (1, 2, 3):
            for bits in runner.BITS:
                folder = self.batch / f'MSIH_mirflickr_f{fold}_s2024_b{bits}'
                training = folder / 'training'
                evaluation = folder / 'evaluation'
                training.mkdir(parents=True)
                evaluation.mkdir()
                runner.write_json(folder / 'batch_complete.json', dict(complete=True))
                codes = np.ones((4, bits), dtype=np.int8)
                codes[1, 0] = -1
                np.savez(training / 'hash_codes.npz', query_rows=self.split['query'], gallery_rows=self.split['gallery'],
                         query_image=codes, query_text=codes, gallery_image=codes, gallery_text=codes)
                torch.save(dict(epoch=10, fold=fold, seed=2024, models=[dict(weight=torch.ones(2))]), training / 'last.pt')
                (training / 'train.jsonl').write_text('\n'.join(json.dumps(dict(epoch=i, loss=1.0)) for i in range(1, 11)))
                directions = {d: {'unseen_semantics': dict(map_all=fold / 10, p50=.5, map50=.4)} for d in ('I2T', 'T2I')}
                for direction in directions:
                    np.savez(evaluation / (direction + '_per_query.npz'),
                             query_rows=self.split['query'], gallery_rows=self.split['gallery'],
                             **{key: np.ones((4, 4)) for key in ('any', 'seen', 'unseen')})
                result = dict(complete=True, main_complete=True, representation='binary_hamming',
                              method='MSIH', dataset='mirflickr', fold=fold, seed=2024, bits=bits,
                              directions=directions, input_sha256={str(training / 'hash_codes.npz'): runner.sha(training / 'hash_codes.npz')})
                if bits == 32:
                    result['supplementary'] = dict(status='complete')
                    supplement = evaluation / 'supplement'
                    supplement.mkdir()
                    records = {}
                    for direction in directions:
                        file = supplement / (direction + '_per_query.npz')
                        np.savez(file, unseen=np.ones((4, 4)))
                        item = dict(status='complete', queries=4, per_query=file.name, per_query_sha256=runner.sha(file))
                        records[direction] = dict(pure_unseen_gallery=item, exclude_train_and_checks=item,
                                                  per_unseen_class={'0': item})
                    runner.write_json(supplement / 'results.json', dict(complete=True, directions=records))
                runner.write_json(evaluation / 'results.json', result)

    def test_real_artifact_schema_and_three_fold_mean(self):
        self.build_batch()
        summary = runner.verify_batch('mirflickr', self.batch)
        self.assertEqual(len(summary['runs']), 15)
        self.assertEqual(len(summary['means']), 5)
        self.assertAlmostEqual(summary['means'][0]['directions']['I2T']['unseen_semantics']['map_all'], .2)
        self.assertEqual(summary['means'][0]['seed_sd_per_fold']['I2T']['unseen_semantics']['map_all'], [None] * 3)
        self.assertTrue((self.batch / 'summary.json').exists())

    def test_empty_global_hashes_rejected(self):
        report = runner.read(self.global_folder / 'report.json')
        report['output_sha256'] = {}
        runner.write_json(self.global_folder / 'report.json', report)
        with self.assertRaisesRegex(ValueError, '必要签名'):
            runner.verify_global('mirflickr')

    def test_collapsed_codes_rejected(self):
        self.build_batch()
        folder = self.batch / 'MSIH_mirflickr_f1_s2024_b32'
        file = folder / 'training/hash_codes.npz'
        with np.load(file) as data:
            values = dict(data)
        values['gallery_text'][:] = 1
        np.savez(file, **values)
        result = runner.read(folder / 'evaluation/results.json')
        result['input_sha256'][str(file)] = runner.sha(file)
        runner.write_json(folder / 'evaluation/results.json', result)
        with self.assertRaisesRegex(ValueError, '坍塌'):
            runner.verify_batch('mirflickr', self.batch)
        self.assertFalse((self.batch / 'summary.json').exists())

if __name__ == '__main__':
    unittest.main()
