"""阶段2汇总：目录发现、种子/折层次及缺项语义。"""
import json
from pathlib import Path
import tempfile
import unittest

from tools.experiments.posthoc.summarize import aggregate, discover_results


def record(fold, seed, value):
    metrics = {k: value for k in ('map_all', 'p50', 'map50')}
    return dict(method='MDVAE', dataset='mirflickr', fold=fold, seed=2024, encoder='itq', bits=32,
                stage=2, stage1_provenance={'seed': seed},
                directions={d: {'unseen_semantics': dict(metrics), 'harmonic': dict(metrics)} for d in ('I2T', 'T2I')})


class SummaryTest(unittest.TestCase):
    def summarize(self, rows, **kwargs):
        return aggregate(rows, methods=['MDVAE'], datasets=['mirflickr'], bits=[32], **kwargs)

    def test_seed_then_fold_and_single_seed_sd(self):
        rows = [record(f, seed, f / 10 + (seed - 2024) / 10) for f in (1, 2, 3) for seed in (2024, 2025)]
        result = self.summarize(rows, seeds=[2024, 2025])[0]
        self.assertAlmostEqual(result['directions']['I2T']['unseen_semantics']['map_all'], .25)
        self.assertAlmostEqual(result['seed_sd_per_fold']['I2T']['unseen_semantics']['map_all'][0], .1 / 2**.5)
        single = self.summarize([record(f, 2024, .2) for f in (1, 2, 3)])[0]
        self.assertEqual(single['seed_sd_per_fold']['I2T']['harmonic']['map_all'], [None] * 3)

    def test_missing_seed_and_duplicate_rejected(self):
        rows = [record(f, seed, .3) for f in (1, 2, 3) for seed in (2024, 2025)]
        with self.assertRaises(ValueError): self.summarize(rows[:-1], seeds=[2024, 2025])
        self.assertEqual(self.summarize(rows[:-1], seeds=[2024, 2025], allow_partial=True), [])
        with self.assertRaises(ValueError): self.summarize(rows + [rows[0]], seeds=[2024, 2025])

    def test_old_new_and_manifest_layouts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = [root / 'MDVAE/MDVAE_mirflickr_fold1_itq_32bit', root / 'MDVAE_mirflickr_f2_s2024/itq/MDVAE_mirflickr_fold2_itq_32bit']
            for fold, path in enumerate(paths, 1):
                path.mkdir(parents=True)
                (path / 'results.json').write_text(json.dumps(record(fold, 2024, .2)))
            (root / 'results.json').write_text(json.dumps({'stage': 2, 'complete': True, 'runs': []}))
            self.assertEqual(len(discover_results(root)), 2)
            manifest = root / 'sources.json'
            manifest.write_text(json.dumps({'results': [str(p.relative_to(root)) for p in paths]}))
            self.assertEqual(len(discover_results(None, manifest)), 2)


if __name__ == '__main__': unittest.main()
