"""冻结 TZSHML 投影，在正式训练行上校准漂移，使用独立检查行验证编码分布。"""
import argparse
import json
import sys
from io import BytesIO
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from evaluation.feature_io import fixed_split, positions, sha
from evaluation.supplement import load_checks
from preprocessing import KernelMap
from tzshml import rsign


def project(features, offsets, kernel, projection):
    return np.concatenate([
        kernel.transform(features[offsets[start:start + 256]]) @ projection
        for start in range(0, len(offsets), 256)
    ])


def distribution(scores, active_bits):
    codes = rsign(scores, active_bits) > 0
    _, counts = np.unique(codes, axis=0, return_counts=True)
    return dict(rows=len(codes), distinct=len(counts), largest_bucket=int(counts.max()),
                largest_fraction=float(counts.max() / len(codes)))


def calibrate(training, output):
    run = json.loads((training / 'run.json').read_text(encoding='utf-8'))
    if run['missing_rate'] != 0:
        raise ValueError('当前漂移校准仅支持完整标签的训练记录')
    splits, features = Path(run['splits']), Path(run['features'])
    dataset = splits.name.removesuffix('_splits')
    labels, split = fixed_split(splits, dataset, run['fold'])
    checks, check_file = load_checks(dataset, run['fold'], labels, split)
    with np.load(training / 'training_mask.npz') as mask:
        if not np.array_equal(mask['complete_rows'], split['train']) or mask['missing_rows'].size:
            raise ValueError('训练行顺序与潜表示不匹配')
    with np.load(training / 'model.npz') as saved:
        model = dict(saved)
    latent = model['V']
    if latent.shape != (len(split['train']), run['code_dimension']):
        raise ValueError('正式训练行与潜表示维度不匹配')
    row_ids = np.load(features / 'row_index.npy')
    train_offsets = positions(row_ids, split['train'])
    check_offsets = positions(row_ids, checks)
    schema = 'TZSHML-frozen-latent-drift-v1'
    report = dict(method=schema, parent=str(training.resolve()), dataset=dataset, fold=run['fold'],
                  bits=run['code_dimension'], active_bits=run['active_bits'], fit_rows=len(train_offsets),
                  checks=len(check_offsets), diagnostics={},
                  sha256={str(path): sha(path) for path in (
                      training / 'model.npz', training / 'preprocessing.npz', training / 'run.json',
                      training / 'training_mask.npz', splits / f"fold_{run['fold']}.npz", check_file,
                      features / 'manifest.json', Path(__file__))})
    with np.load(training / 'preprocessing.npz') as prep:
        for i, modality in enumerate(('image', 'text'), 1):
            kernel = KernelMap.from_state(prep, modality)
            projection, shift = model[f'P{i}'], model[f't{i}']
            x = np.load(features / (modality + '.npy'), mmap_mode='r')
            a = project(x, train_offsets, kernel, projection)
            h = project(x, check_offsets, kernel, projection)
            # 固定 V、P，按实际推理分数 A-t 拟合 V；同目标两模态均值对齐后，
            # 跨模态平方误差关于漂移的梯度也为零。
            updated = (a - latent).mean(axis=0, keepdims=True)
            report['diagnostics'][modality] = {
                scope: {name: distribution(values - t, run['active_bits'])
                        for name, t in [('author', shift), ('calibrated', updated)]}
                for scope, values in [('train', a), ('check', h)]
            }
            model[f't{i}'] = updated
    model['drift_calibration_report'] = json.dumps(report, ensure_ascii=False, allow_nan=False)
    buffer = BytesIO()
    np.savez_compressed(buffer, **model)
    with output.open('xb') as target:
        target.write(buffer.getbuffer())
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training', type=Path, required=True, help='原始正式实验的 training 目录')
    parser.add_argument('--output', type=Path, required=True, help='独立的新模型 NPZ，禁止覆盖')
    args = parser.parse_args()
    print(json.dumps(calibrate(args.training, args.output), ensure_ascii=False, indent=2))
