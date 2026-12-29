"""MSIH 按数据集重跑；验收当前协议全折四码长后可显式清理可再生头特征。"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from tools.runtime.config import PROTOCOL, MANIFEST_ID
from evaluation.api import fixed_split, sha, write_json
from tools.experiments.posthoc.summarize import aggregate
from tools.runtime.config import dataset_paths, settings, folds_for
from tools.runtime.evaluate_hash import load_codes

DATASETS = ('mirflickr', 'coco2017', 'nuswide')
BITS = (16, 32, 64, 128)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_global(dataset):
    """独立全局矩阵必须完整且匹配当前固定索引，才允许丢弃导出源缓存。"""
    paths = dataset_paths(dataset)
    folder = paths['global_features']
    report = read(folder / 'report.json')
    require(report['status'] == 'complete' and report['dataset'] == dataset, '全局导出未完成')
    require(report['source_metadata_sha256'] == sha(paths['heads'] / 'metadata.json'), '全局特征来源变化')
    require({'image.npy', 'text.npy', 'labels.npy', 'row_indices.npy'} <= set(report['output_sha256']), '全局导出缺少必要签名')
    for name, digest in report['output_sha256'].items():
        file = folder / name
        require(file.resolve().parent == folder.resolve() and sha(file) == digest, '全局产物签名不符: ' + name)
    labels, split = fixed_split(paths['splits'], dataset, 1)
    rows = np.load(folder / 'row_indices.npy', allow_pickle=False)
    np.testing.assert_array_equal(rows, np.sort(split['eligible']))
    np.testing.assert_array_equal(np.load(folder / 'labels.npy', allow_pickle=False), labels[rows])
    for modality in ('image', 'text'):
        values = np.load(folder / (modality + '.npy'), mmap_mode='r', allow_pickle=False)
        require(values.shape == (len(rows), 512) and np.isfinite(values).all(), '全局特征无效')
    return dict(samples=len(rows), report_sha256=sha(folder / 'report.json'))


def verify_supplement(folder):
    report = read(folder / 'results.json')
    require(report['complete'], '32 bit 补充评价未完成')
    for direction in ('I2T', 'T2I'):
        entries = report['directions'][direction]
        names = ('pure_unseen_gallery', 'exclude_train_and_checks') if PROTOCOL == 'v1' else ('pure_unseen_gallery', 'pure_seen', 'extended')
        values = [entries[name] for name in names]
        values += list(entries['per_unseen_class'].values())
        for item in values:
            if item['status'] == 'no_queries':
                require(item['queries'] == 0, '空查询状态不符')
                continue
            require(item['status'] == 'complete', '补充评价缺项')
            file = folder / item['per_query']
            require(file.resolve().parent == folder.resolve() and sha(file) == item['per_query_sha256'],
                    '补充逐查询产物变化')


def verify_batch(dataset, batch):
    """复用真实结果的聚合实现；验收失败时保留全部输入缓存。"""
    import torch
    completion = read(batch / 'complete.json')
    require(completion['complete'] and completion['count'] == len(folds_for(dataset))*len(BITS), '本数据集全折实验未完成')
    records, signatures, diversity = [], {}, {}
    for fold in folds_for(dataset):
        _, split = fixed_split(dataset_paths(dataset)['splits'], dataset, fold)
        for bits in BITS:
            folder = batch / f'MSIH_{dataset}_f{fold}_s2026_b{bits}'
            require(read(folder / 'batch_complete.json')['complete'], '任务未完成')
            evaluation = folder / 'evaluation'
            result = read(evaluation / 'results.json')
            require(result['complete'] and result['main_complete'] and result['representation'] == 'binary_hamming',
                    '正式评价未完成')
            require(result.get("protocol") == PROTOCOL and result.get("manifest_id", MANIFEST_ID) == MANIFEST_ID, "禁止复用旧评分")
            require((result['method'], result['dataset'], result['fold'], result['seed'], result['bits'])
                    == ('MSIH', dataset, fold, 2026, bits), '结果身份不符')
            for name, digest in result['input_sha256'].items():
                require(sha(Path(name)) == digest, '正式评价输入变化: ' + name)
            codes = load_codes(folder / 'training/hash_codes.npz', split, 'MSIH')
            diagnostic = {key: dict(unique_codes=len(np.unique(value, axis=0)), positive_fraction_per_bit=(value > 0).mean(0).tolist())
                          for key, value in codes.items()}
            write_json(folder / 'code_diagnostics.json', diagnostic)
            diversity[folder.name] = diagnostic
            for key, value in codes.items():
                require(value.shape[1] == bits and diagnostic[key]['unique_codes'] > 1, '哈希码长错误或全部坍塌')
            state = torch.load(folder / 'training/last.pt', map_location='cpu',weights_only=False)
            epochs = 100 if dataset == 'coco2017' else 10
            require(state['epoch'] == epochs and state['fold'] == fold and state['seed'] == 2026,
                    '最终模型身份或轮数不符')
            history = [json.loads(line) for line in (folder / 'training/train.jsonl').read_text().splitlines()]
            require([r['epoch'] for r in history] == list(range(1, epochs + 1))
                    and all(np.isfinite(r['loss']) for r in history), '训练历史不完整')
            for weights in state['models']:
                require(all(torch.isfinite(v).all().item() for v in weights.values()), '最终模型非有限值')
            for direction in ('I2T', 'T2I'):
                with np.load(evaluation / (direction + '_per_query.npz'), allow_pickle=False) as data:
                    np.testing.assert_array_equal(data['query_rows'], split['query'])
                    np.testing.assert_array_equal(data['gallery_rows'], split['gallery'])
                    require(all(data[k].shape == (len(split['query']), 4) and np.isfinite(data[k]).all()
                                for k in ('any', 'seen', 'unseen')), '逐查询结果缺失或无效')
            if bits == 32:
                require(result['supplementary']['status'] == 'complete', '32 bit 缺少补充评价')
                verify_supplement(evaluation / 'supplement')
            records.append(dict(result, encoder='native'))
            signatures[str(evaluation / 'results.json')] = sha(evaluation / 'results.json')
    # 与后置哈希共用先种子、后折等权汇总函数，仅将身份标为原生哈希。
    means = aggregate(records, methods=['MSIH'], datasets=[dataset], encoders=['native'],
                      bits=list(BITS), seeds=[2026])
    global_validation = verify_global(dataset) if dataset_paths(dataset)['global_features'].exists() else None
    summary = dict(complete=True, protocol=PROTOCOL, manifest_id=MANIFEST_ID, method='MSIH', dataset=dataset, runs=records, means=means,
                   result_sha256=signatures, global_validation=global_validation,
                   training_seeds=[2026], seed_standard_deviation=None, code_diagnostics=diversity)
    write_json(batch / 'summary.json', summary)
    return summary


def cleanup_heads(dataset, batch):
    """只删固定 features 目录中的行号文件；拒绝链接、额外文件及越界路径。"""
    paths = dataset_paths(dataset)
    parent = paths['heads']
    target = parent / 'features'
    expected_parent = settings()['data'] / 'features' / (dataset + '_clip_heads')
    require(parent == expected_parent and parent.resolve() == parent and not target.is_symlink(),
            '清理路径包含链接或偏离约定')
    require(target.resolve() == expected_parent.resolve() / 'features', '清理目标越界')
    _, split = fixed_split(paths['splits'], dataset, 1)
    expected = {f'{int(row):08d}.npy' for row in split['eligible']}
    files = list(target.iterdir())
    require({p.name for p in files} == expected and all(p.is_file() and not p.is_symlink() for p in files),
            '头特征目录含额外文件、缺失文件或链接，保留现场')
    total = sum(p.stat().st_size for p in files)
    record = dict(status='validated', target=str(target.resolve()), files=len(files), bytes=total,
                  summary_sha256=sha(batch / 'summary.json'), deleted_files=0, deleted_bytes=0)
    write_json(batch / 'cleanup.json', record)
    for file in files:
        size = file.stat().st_size
        file.unlink()
        record['deleted_files'] += 1
        record['deleted_bytes'] += size
        if record['deleted_files'] % 1000 == 0:
            write_json(batch / 'cleanup.json', record)
    target.rmdir()
    record['status'] = 'complete'
    write_json(batch / 'cleanup.json', record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--gpus', nargs='+', type=int, choices=(0, 1), default=[0, 1])
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--cleanup-heads', action='store_true')
    args = parser.parse_args()
    if PROTOCOL == 'v1' and args.cleanup_heads:
        parser.error('v1 使用流式特征，不清理共用缓存')
    require(len(set(args.datasets)) == len(args.datasets) and len(set(args.gpus)) == len(args.gpus), '重复数据集或GPU')
    output = args.output.expanduser().resolve()
    commands = [[sys.executable, '-B', '-u', '-m', 'tools.experiments.batch_rerun', '--mode', 'run',
                 '--methods', 'MSIH', '--datasets', dataset, '--bits', *map(str, BITS),
                 '--gpus', *map(str, args.gpus), '--output', str(output / dataset)] for dataset in args.datasets]
    plan = dict(protocol=PROTOCOL, manifest_id=MANIFEST_ID, datasets=args.datasets, runs=sum(len(folds_for(ds))*len(BITS) for ds in args.datasets), commands=commands,
                cleanup_heads=args.cleanup_heads, preserve='raw data, splits, global features, contracts, final models/codes/evaluation/logs')
    if not args.execute:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'plan.json', plan)
    for dataset, command in zip(args.datasets, commands):
        subprocess.run(command, cwd=settings()['root'], check=True)
        batch = output / dataset
        verify_batch(dataset, batch)
        if args.cleanup_heads:
            cleanup_heads(dataset, batch)
    write_json(output / 'complete.json', dict(complete=True, datasets=args.datasets, runs=plan['runs']))


if __name__ == '__main__':
    main()
