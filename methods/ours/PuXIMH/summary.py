import json
import numpy as np
from evaluation.api import write_json
from tools.runtime.config import DATASETS
from .quantization import BITS


def summarize(root, datasets=DATASETS, folds=(1, 2, 3), seeds=(2024, 2025, 2026)):
    report = []
    three_folds = sorted(folds) == [1, 2, 3]
    for ds in datasets:
        for representation in ('continuous', *(f'adc{b}' for b in BITS)):
            records = []
            for fold in folds:
                scores = []
                for seed in seeds:
                    base = root / ds / f'fold{fold}' / f'seed{seed}' / representation
                    if representation == 'continuous':
                        result = json.loads((base / 'results.json').read_text())
                        assert result['complete']
                        scores.append(result['directions'])
                    else:
                        identity = json.loads((base / 'representation.json').read_text())
                        if not identity['complete'] or identity['representation'] != 'pq_adc':
                            raise ValueError('PQ/ADC 结果身份不符')
                        scores.append(json.loads((base / 'directions.json').read_text()))
                records.append(scores)
            for direction, groups in records[0][0].items():
                for group in groups:
                    for metric in ('map_all', 'p50', 'map50'):
                        raw = [[s[direction][group][metric] for s in fold] for fold in records]
                        if any(v is None for fold in raw for v in fold):
                            means, deviations, mean, fold_sd = [None] * len(folds), [None] * len(folds), None, None
                        else:
                            values = np.asarray(raw, dtype=float)
                            if not np.isfinite(values).all(): raise ValueError('非有限汇总指标')
                            means = values.mean(axis=1).tolist()
                            deviations = values.std(axis=1, ddof=1).tolist() if len(seeds) > 1 else [None] * len(folds)
                            mean = float(np.mean(means)) if three_folds else None
                            fold_sd = float(np.std(means, ddof=1)) if three_folds else None
                        report.append(dict(dataset=ds, representation=representation,
                            comparison_group='continuous_cosine' if representation == 'continuous' else 'PQ-ADC',
                            hamming_main_table_eligible=False, direction=direction, group=group, metric=metric,
                            mean=mean, folds=list(folds), fold_means=means, fold_sd=fold_sd,
                            seed_sd_per_fold=deviations))
    write_json(root / 'summary.json', dict(complete=True, complete_scope='requested datasets/folds/seeds',
        three_fold_summary_complete=three_folds, datasets=list(datasets), folds=list(folds), seeds=list(seeds),
        comparison_groups=['continuous_cosine', 'PQ-ADC'], hamming_main_table_eligible=False, results=report))
