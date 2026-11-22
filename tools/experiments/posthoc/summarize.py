"""汇总完整候选矩阵：核验逐查询产物与三折均值，供实验表精确回填。"""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from evaluation.api import fixed_split, sha, write_json
from .features import unpack

METHODS = ['JFSE', 'MDVAE', 'DePro-ML', 'PuXIM-ML']
DATASETS = ['nuswide', 'coco2017', 'mirflickr']
BITS = [8, 16, 32, 64, 128]
CORE = ['seen_semantics', 'unseen_semantics', 'pure_unseen', 'mixed_unseen_semantics']
FIELDS = ['map_all', 'p50', 'map50']


def aggregate(records, allow_partial=False, methods=METHODS, datasets=DATASETS,
              encoders=('itq',), bits=BITS, seeds=(2024,)):
    expected = set(itertools.product(methods, datasets, (1, 2, 3), encoders, bits, seeds))
    def key(r):
        return (r['method'], r['dataset'], r['fold'], r['encoder'], r['bits'],
                r.get('training_seed', r.get('stage1_provenance', {}).get('seed', r['seed'])))
    indexed = {key(r): r for r in records}
    if len(indexed) != len(records) or not set(indexed) <= expected or (not allow_partial and set(indexed) != expected):
        missing = sorted(expected - set(indexed))
        raise ValueError(f'结果重复、范围不符或缺少预定折/种子；缺少 {len(missing)} 项: {missing[:8]}')
    means = []
    for method, dataset, encoder, length in itertools.product(methods, datasets, encoders, bits):
        keys = [[(method, dataset, f, encoder, length, seed) for seed in seeds] for f in (1, 2, 3)]
        if any(k not in indexed for fold in keys for k in fold):
            continue
        folds = [[indexed[k] for k in fold] for fold in keys]
        directions, fold_metrics, seed_sd = {}, {}, {}
        for direction in ('I2T', 'T2I'):
            directions[direction], fold_metrics[direction], seed_sd[direction] = {}, {}, {}
            for group in folds[0][0]['directions'][direction]:
                directions[direction][group], fold_metrics[direction][group], seed_sd[direction][group] = {}, {}, {}
                for field in FIELDS:
                    raw = [[r['directions'][direction][group][field] for r in fold] for fold in folds]
                    if any(v is None for fold in raw for v in fold):
                        mean, per_fold, deviations = None, [None] * 3, [None] * 3
                    else:
                        values = np.asarray(raw, dtype=float)
                        if not np.isfinite(values).all(): raise ValueError('非有限汇总指标')
                        per_fold = values.mean(axis=1).tolist()
                        mean = float(np.mean(per_fold))
                        deviations = values.std(axis=1, ddof=1).tolist() if len(seeds) > 1 else [None] * 3
                    directions[direction][group][field] = mean
                    fold_metrics[direction][group][field] = per_fold
                    seed_sd[direction][group][field] = deviations
        means.append(dict(method=method, dataset=dataset, encoder=encoder, bits=length, folds=[1, 2, 3],
                          seeds=list(seeds), representation='binary_hamming', directions=directions,
                          fold_means=fold_metrics, seed_sd_per_fold=seed_sd))
    return means


def check_run(run, folder, split_cache):
    if not run['complete'] or run['pilot'] or run['stage'] != 2 or run['protocol'] != '1.1.3':
        raise ValueError('非完整预算阶段2产物')
    assert run['fit_pairs'] == 5000
    if run.get('representation', 'binary_hamming') != 'binary_hamming':
        raise ValueError('PQ/ADC 等非汉明结果须独立汇总')
    if run['encoder'] == 'bihalf':
        assert run['fit_config'] == dict(epochs = 100, batch_size = 32, lr = 1e-4, gamma = 6., seed = run['seed'])
        history = json.loads((folder / 'fit_history.json').read_text())
        assert len(history) == 100 and all(x['steps'] == 313 and np.isfinite(x['loss']) for x in history)
        assert run['parameter_change_l2'] > 0
    else:
        assert json.loads((folder / 'fit_history.json').read_text())['fit_vectors'] == 10000
    key = (run['dataset'], run['fold'])
    if key not in split_cache:
        split_cache[key] = fixed_split(run['stage1_provenance']['splits'], *key)
    labels, split = split_cache[key]
    np.testing.assert_array_equal(np.load(folder / 'fit_rows.npy'), split['train'])
    assert sha(folder / 'encoder.npz') == run['parameters_sha256']
    assert sha(folder / 'codes_packed.npz') == run['codes_sha256']
    with np.load(folder / 'codes_packed.npz', allow_pickle = False) as z:
        assert int(z['bits']) == run['bits']
        for subset in ['query', 'gallery']:
            np.testing.assert_array_equal(z[subset + '_rows'], split[subset])
            for mod in ['image', 'text']:
                packed = z[subset + '_' + mod]
                assert packed.dtype == np.uint8 and packed.shape == (len(split[subset]), (run['bits'] + 7) // 8)
                assert unpack(packed[:17], run['bits']).shape == (17, run['bits'])
    ql = labels[split['query']]
    seen = ql[:, split['seen_columns']].any(1);
    unseen = ql[:, split['unseen_columns']].any(1)
    groups = {
        'seen_semantics': ('seen', seen), 'unseen_semantics': ('unseen', unseen),
        'pure_unseen': ('unseen', unseen & ~seen), 'mixed_unseen_semantics': ('unseen', seen & unseen),
        'pure_seen_any_label': ('any', seen & ~unseen), 'pure_unseen_any_label': ('any', unseen & ~seen),
        'mixed_any_label': ('any', seen & unseen), 'overall_any_label': ('any', np.ones(len(ql), bool))
    }
    for direction in ['I2T', 'T2I']:
        with np.load(folder / (direction + '_per_query.npz'), allow_pickle = False) as z:
            np.testing.assert_array_equal(z['query_rows'], split['query'])
            for field in ['any', 'seen', 'unseen']:
                assert z[field].shape == (4000, 4) and np.isfinite(z[field]).all()
            for group, (scope, mask) in groups.items():
                values = z[scope][mask];
                metric = run['directions'][direction][group]
                assert metric['queries'] == int(mask.sum()) and metric['gallery_count'] == len(split['gallery'])
                assert metric['zero_positive_queries'] == int((values[:, 3] == 0).sum())
                for col, field in enumerate(FIELDS):
                    if len(values):
                        assert abs(float(values[:, col].mean()) - metric[field]) < 1e-12
                        assert -1e-12 <= metric[field] <= 1 + 1e-12
                    else:
                        assert metric[field] is None
        for field in FIELDS:
            a = run['directions'][direction]['seen_semantics'][field]
            b = run['directions'][direction]['unseen_semantics'][field]
            expected = 2 * a * b / (a + b) if a + b else 0.
            assert abs(expected - run['directions'][direction]['harmonic'][field]) < 1e-12


def discover_results(batch, manifest=None):
    """兼容旧方法目录、新批量嵌套目录和显式单实验结果清单。"""
    if manifest is not None:
        document = json.loads(manifest.read_text(encoding='utf-8'))
        sources = [Path(x) if Path(x).is_absolute() else manifest.parent / x for x in document['results']]
    else:
        sources = [batch]
    paths = set()
    for source in sources:
        if not source.exists(): raise FileNotFoundError(source)
        paths.update([source] if source.is_file() else source.rglob('results.json'))
    runs = []
    for path in sorted(paths):
        record = json.loads(path.read_text(encoding='utf-8'))
        # 汇总容器也叫 results.json，只读取带独立编码器身份的叶子结果。
        if record.get('stage') == 2 and 'encoder' in record:
            runs.append((record, path.parent))
    if not runs: raise ValueError('没有找到阶段2哈希评价结果')
    return runs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--batch', type=Path, help='旧批次、新批量或单实验阶段2结果的共同目录')
    inputs.add_argument('--manifest', type=Path, help='JSON results 列表，元素为结果文件或目录')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--allow-partial', action='store_true', help='只汇总具备全部预定种子及三折的组合')
    p.add_argument('--methods', nargs='+', default=METHODS)
    p.add_argument('--datasets', nargs='+', default=DATASETS)
    p.add_argument('--encoders', nargs='+', choices=['bihalf', 'sh', 'itq', 'agh'], default=['itq'])
    p.add_argument('--bits', nargs='+', type=int, choices=BITS, default=BITS)
    p.add_argument('--seeds', nargs='+', type=int, default=[2024], help='阶段1训练种子；与量化拟合种子分别记录')
    args = p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    for name in ('methods', 'datasets', 'encoders', 'bits', 'seeds'):
        values = getattr(args, name)
        if len(values) != len(set(values)): p.error(name + ' 有重复项')
    records, signatures, split_cache, paths = [], {}, {}, []
    expected = len(args.methods) * len(args.datasets) * 3 * len(args.encoders) * len(args.bits) * len(args.seeds)
    for r, folder in discover_results(args.batch, args.manifest):
        training_seed = r.get('stage1_provenance', {}).get('seed', r['seed'])
        if not (r['method'] in args.methods and r['dataset'] in args.datasets and r['encoder'] in args.encoders
                and r['bits'] in args.bits and training_seed in args.seeds):
            continue
        check_run(r, folder, split_cache)
        for file, digest in r['input_sha256'].items():
            if file in signatures and signatures[file] != digest: raise ValueError('不同运行引用了不同内容: ' + file)
            signatures[file] = digest
        records.append(r | dict(training_seed=training_seed))
        paths.append(str(folder))
        print('VERIFIED', r['method'], r['dataset'], r['fold'], training_seed, r['bits'], flush=True)
    means = aggregate(records, args.allow_partial, args.methods, args.datasets, args.encoders, args.bits, args.seeds)
    for file, digest in signatures.items():
        if sha(file) != digest: raise ValueError('输入文件签名发生变化: ' + file)
    args.output.mkdir(parents=True)
    # 由项目程序生成完整三折均值；表格只做映射与百分数显示，不重新定义评分。
    policy = (args.batch if args.batch is not None else args.manifest.parent) / 'execution_policy.json'
    execution_policy = json.loads(policy.read_text()) if policy.exists() else { }
    timing_note = ('本批次先并行启动后串行执行；初始作业计时受并发和调度暂停影响。保留原始墙钟耗时，不用于候选速度排名。'
                                 if 'paused workers' in execution_policy.get(
        'policy', ''
        ) else '保留原始墙钟耗时；比较效率时须核对设备、并发负载与评价计时范围。')
    write_json(
        args.output / 'results.json', dict(
            complete = len(records) == expected, expected = expected, verified = True, runs = records, means = means,
            protocol = '1.1.3', representation = 'binary_hamming', encoders = args.encoders, training_seeds = args.seeds, candidate_status = 'ITQ rerun' if args.encoders == ['itq'] else 'explicit encoder comparison', timing_note = timing_note
            )
        )
    headers = ['method', 'dataset', 'fold', 'training_seed', 'encoder', 'bits', 'direction', 'scope', 'map_all', 'p50', 'map50']
    with (args.output / 'metrics.csv').open('w', encoding = 'utf-8-sig', newline = '') as f:
        w = csv.writer(f);
        w.writerow(headers)
        for r in records + means:
            for direction, groups in r['directions'].items():
                for group, m in groups.items():
                    w.writerow(
                        [
                            r['method'], r['dataset'], r.get('fold', 'mean_3_folds'), r.get('training_seed', 'mean_seeds'), r['encoder'], r['bits'], direction, group,
                            *[m[k] for k in FIELDS]
                        ]
                        )
    diagnostics = []
    for r, folder in zip(records, paths):
        diagnostics.append(
            dict(
                method = r['method'], dataset = r['dataset'], fold = r['fold'], encoder = r['encoder'], bits = r['bits'],
                diagnostics = r['diagnostics'], fit_seconds = r['fit_seconds'], result_directory = folder
                )
            )
    write_json(args.output / 'diagnostics.json', diagnostics)
    write_json(
        args.output / 'validation.json', dict(
            complete = True, runs = len(records), three_fold_means = len(means),
            full_matrix_complete = len(records) == expected, per_query_and_harmonic_verified = True,
            fit_rows_exact = True, source_files_verified = len(signatures), input_sha256 = signatures,
            summarizer_sha256 = sha(__file__)
            )
        )
    print('VERIFIED SNAPSHOT', len(records), len(means), args.output, flush = True)


if __name__ == '__main__': main()
