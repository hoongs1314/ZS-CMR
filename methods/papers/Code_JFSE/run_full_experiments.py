"""JFSE 三数据集×三折编排。默认只核验并展示计划，--launch 才启动后台训练。"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import traceback

import numpy as np

PROJECT = Path(__file__).resolve().parent
PROCESSED = Path('/home/gmn/datasets/processed')
GPU_PYTHON = Path('/home/gmn/miniconda3/envs/jfse_tf215_gpu/bin/python')
EVAL_PYTHON = Path('/home/gmn/miniconda3/envs/zscmr_torch221/bin/python')
DATASETS = {'nuswide': (190421, 21), 'coco2017': (122218, 80), 'mirflickr': (22483, 24)}
MODEL_FILES = ['run_gzsl.py', 'train.py', 'base_model.py', 'flip_gradient.py',
               'losses.py', 'utils.py', 'tf_compat.py', 'runtime.py', 'check_gpu.py']


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    temp.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def preflight():
    """只读数据核验：不导入 TensorFlow、不创建进程、不运行模型。"""
    if 'CUDA_VISIBLE_DEVICES' in os.environ:
        raise RuntimeError('请先取消 CUDA_VISIBLE_DEVICES，入口使用物理 GPU 0')
    for interpreter in (GPU_PYTHON, EVAL_PYTHON):
        assert interpreter.is_file() and os.access(interpreter, os.X_OK), str(interpreter)
    checked = {}
    for dataset, (count, classes) in DATASETS.items():
        data = PROCESSED / (dataset + '_zscmr_clip_global_v1')
        semantic = PROCESSED / (dataset + '_zscmr_class_semantics_v1')
        splits = PROCESSED / (dataset + '_gzsl_v2')
        report, meta = read_json(data / 'report.json'), read_json(semantic / 'metadata.json')
        assert report['status'] == 'complete' and report['dataset'] == dataset
        assert report['samples'] == count and report['all_feature_arrays_validated']
        names = [c['name'] for c in read_json(splits / 'classes.json')['columns']]
        assert len(names) == classes and meta['class_names'] == names
        assert meta['classes_sha256'] == sha(splits / 'classes.json') == sha(data / 'classes.json')
        assert sha(semantic / 'class_semantics.npy') == meta['sha256']
        semantics = np.load(semantic / 'class_semantics.npy', allow_pickle=False)
        assert semantics.shape == (classes, 512) and np.isfinite(semantics).all()
        required = ['image.npy', 'text.npy', 'labels.npy', 'row_indices.npy', 'classes.json']
        required += ['fold_%d.npz' % i for i in (1, 2, 3)]
        for name in required:
            assert sha(data / name) == report['output_sha256'][name], str(data / name)
        for name, digest in report['split_sha256'].items():
            assert sha(splits / name) == digest, str(splits / name)
        rows = np.load(data / 'row_indices.npy', allow_pickle=False)
        labels = np.load(data / 'labels.npy', allow_pickle=False)
        original_labels = np.load(splits / 'labels_task.npy', allow_pickle=False)
        assert rows.shape == (count,) and np.all(np.diff(rows) > 0)
        assert labels.shape == (count, classes) and np.array_equal(labels, original_labels[rows])
        for name in ('image.npy', 'text.npy'):
            values = np.load(data / name, mmap_mode='r', allow_pickle=False)
            assert values.shape == (count, 512) and values.dtype == np.float32
        for fold in (1, 2, 3):
            name = 'fold_%d.npz' % fold
            assert sha(data / name) == sha(splits / name)
            with np.load(data / name, allow_pickle=False) as f:
                train, query, gallery = (f[k] for k in ('train', 'query', 'gallery'))
                assert len(train) == 5000 and len(query) == 4000 and len(gallery) == count - 4000
                assert not np.intersect1d(train, query).size and not np.intersect1d(query, gallery).size
                assert np.isin(train, gallery).all() and np.array_equal(np.union1d(query, gallery), rows)
                assert not original_labels[train][:, f['unseen_columns']].any()
                assert original_labels[query][:, f['unseen_columns']].any(1).sum() == 2000
        checked[dataset] = {'data': str(data), 'semantics': str(semantic), 'splits': str(splits),
                            'samples': count, 'classes': classes, 'folds': [1, 2, 3],
                            'report_sha256': sha(data / 'report.json'),
                            'semantics_sha256': meta['sha256'], 'split_sha256': report['split_sha256']}
    return checked


def commands(config, source, output):
    jobs = []
    model = source / 'ZS-CMR/methods/papers/Code_JFSE/run_gzsl.py'
    evaluator = source / 'ZS-CMR/evaluation/legacy/evaluate_codes_legacy.py'
    for dataset, paths in config['datasets'].items():
        for fold in (1, 2, 3):
            name = '%s_fold%d' % (dataset, fold)
            destination = output / name
            train = [str(GPU_PYTHON), '-u', '-B', str(model), '--mode', 'train', '--device', 'gpu:0',
                     '--data', paths['data'], '--semantics', paths['semantics'], '--fold', str(fold),
                     '--output', str(destination)]
            for key in ('epochs', 'batch_size', 'unseen_batch_size', 'bits', 'seed', 'hash_seed',
                        'beta_da', 'gamma_adv', 'lambda_cyc'):
                train += ['--' + key.replace('_', '-'), str(config[key])]
            evaluate = [str(EVAL_PYTHON), '-u', '-B', str(evaluator), '--codes', str(destination / 'codes.npz'),
                        '--splits', paths['splits'], '--fold', str(fold), '--output', str(destination / 'metrics.json')]
            jobs.append({'name': name, 'dataset': dataset, 'fold': fold, 'output': str(destination),
                         'train': train, 'evaluate': evaluate})
    return jobs


def snapshot(config, run_dir):
    root = Path(config['project']).parents[3]
    relative = ['ZS-CMR/methods/papers/Code_JFSE/' + name for name in MODEL_FILES]
    relative += ['ZS-CMR/methods/papers/Code_JFSE/environment.gpu.explicit.txt',
                 'ZS-CMR/methods/papers/Code_JFSE/requirements.gpu.lock.txt',
                 'ZS-CMR/methods/papers/MSIH/gzsl_metrics.py', 'ZS-CMR/evaluation/legacy/evaluate_codes_legacy.py']
    hashes = {}
    for name in relative:
        target = run_dir / 'source' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / name, target)
        hashes[name] = sha(target)
    write_json(run_dir / 'source_sha256.json', hashes)


def summarize(run_dir, results):
    rows, values = [], {}
    for result in results:
        for representation in ('hamming', 'continuous_cosine'):
            for direction, groups in result['metrics'][representation].items():
                for group, score in groups.items():
                    rows.append([result['dataset'], result['fold'], representation, direction, group,
                                 score['map'], score['queries']])
                    key = (result['dataset'], representation, direction, group)
                    values.setdefault(key, []).append(score['map'])
    for (dataset, representation, direction, group), scores in values.items():
        if len(scores) == 3:
            mean = sum(scores) / 3 if all(x is not None for x in scores) else None
            rows.append([dataset, 'mean_3_folds', representation, direction, group, mean, ''])
    with (run_dir / 'summary.csv').open('w', encoding='utf-8-sig', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['dataset', 'fold', 'representation', 'direction', 'query_group', 'MAP@50', 'queries'])
        writer.writerows(rows)
    write_json(run_dir / 'results.json', {'completed_jobs': len(results), 'expected_jobs': 9, 'results': results})


def worker(run_dir):
    import fcntl
    config = read_json(run_dir / 'config.json')
    state = {'status': 'starting', 'pid': os.getpid(), 'started_at': now(), 'completed_jobs': 0}
    child = None

    def event(kind, **details):
        record = dict(time=now(), event=kind, **details)
        with (run_dir / 'events.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
        print(json.dumps(record, ensure_ascii=False), flush=True)

    def stop(signum, frame):
        if child is not None and child.poll() is None:
            child.terminate()
        raise KeyboardInterrupt('received signal %d' % signum)

    def execute(command, name):
        nonlocal child
        started = now()
        log = run_dir / 'logs' / (name + '.log')
        event('stage_start', name=name, command=command, log=str(log))
        state.update(status='running', stage=name, stage_started_at=started)
        with log.open('w', encoding='utf-8') as stream:
            stream.write(json.dumps({'started_at': started, 'command': command}) + '\n')
            stream.flush()
            env = dict(os.environ, PYTHONUNBUFFERED='1', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')
            child = subprocess.Popen(command, cwd=run_dir / 'source/ZS-CMR/methods/papers/Code_JFSE',
                                     env=env, stdout=stream, stderr=subprocess.STDOUT)
            state['child_pid'] = child.pid
            write_json(run_dir / 'status.json', state)
            code = child.wait()
            stream.write('\n' + json.dumps({'finished_at': now(), 'exit_code': code}) + '\n')
        child = None
        state.pop('child_pid', None)
        event('stage_end', name=name, exit_code=code)
        if code:
            raise RuntimeError('%s failed with exit code %d; see %s' % (name, code, log))

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    lock = None
    try:
        lock = (Path(config['project']) / '.full_training_gpu0.lock').open('a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert preflight() == config['datasets'], '输入文件在启动前发生变化'
        for name, digest in read_json(run_dir / 'source_sha256.json').items():
            assert sha(run_dir / 'source' / name) == digest, name
        jobs = commands(config, run_dir / 'source', Path(config['output']))
        write_json(run_dir / 'commands.json', jobs)
        execute([str(GPU_PYTHON), '-u', '-B', str(run_dir / 'source/ZS-CMR/methods/papers/Code_JFSE/check_gpu.py'),
                 '--output', str(run_dir / 'gpu_validation.json')], 'gpu_preflight')
        results = []
        for job in jobs:
            execute(job['train'], job['name'] + '_train')
            record = read_json(Path(job['output']) / 'run.json')
            assert record['mode'] == 'train' and record['epochs'] == config['epochs']
            assert record['steps'] == config['epochs'] * math.ceil(5000 / config['batch_size'])
            assert record['fold'] == job['fold'] and record['dataset'] == job['dataset']
            assert record['device_info']['physical_index'] == 0
            for name in ('model.index', 'codes.npz', 'scalers.npz', 'hash_projection.npy'):
                assert (Path(job['output']) / name).is_file(), name
            execute(job['evaluate'], job['name'] + '_evaluate')
            metrics = read_json(Path(job['output']) / 'metrics.json')
            assert not metrics['smoke'] and metrics['query_count'] == 4000
            assert metrics['gallery_count'] == DATASETS[job['dataset']][0] - 4000
            results.append({'dataset': job['dataset'], 'fold': job['fold'], 'output': job['output'], 'metrics': metrics})
            summarize(run_dir, results)
            state['completed_jobs'] = len(results)
            write_json(run_dir / 'status.json', state)
        state['status'] = 'complete'
        event('complete', completed_jobs=9)
        return 0
    except (Exception, KeyboardInterrupt) as error:
        state.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', error=str(error))
        event(state['status'], error=str(error))
        traceback.print_exc()
        return 1
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        state['finished_at'] = now()
        state.pop('child_pid', None)
        write_json(run_dir / 'status.json', state)
        if lock is not None:
            lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--plan', action='store_true', help='默认：只读核验并展示 9 组命令')
    mode.add_argument('--launch', action='store_true', help='启动后台完整训练和评价')
    mode.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--plan-output', type=Path, help='只保存核验后的计划 JSON，不训练')
    for name, default in [('epochs', 500), ('batch-size', 64), ('unseen-batch-size', 0),
                          ('bits', 64), ('seed', 2024), ('hash-seed', 2024)]:
        parser.add_argument('--' + name, type=int, default=default)
    for name, default in [('beta-da', 0.0001), ('gamma-adv', 0.01), ('lambda-cyc', 0.1)]:
        parser.add_argument('--' + name, type=float, default=default)
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker.resolve())
    if min(args.epochs, args.batch_size, args.bits) <= 0 or args.unseen_batch_size < 0:
        parser.error('epochs, batch-size, bits 必须为正，unseen-batch-size 不可为负')
    if not (0 <= args.seed < 2**32 - 1 and 0 <= args.hash_seed < 2**32):
        parser.error('随机种子超出 NumPy RandomState 范围')
    if not all(math.isfinite(v) and v > 0 for v in (args.beta_da, args.gamma_adv, args.lambda_cyc)):
        parser.error('损失权重必须为有限正数')
    config = {key: value for key, value in vars(args).items() if key not in ('plan', 'launch', 'worker', 'plan_output')}
    config.update(project=str(PROJECT), datasets=preflight(), created_at=now(), device='physical GPU 0',
                  training_seed_policy='same model seed per independent fold; no cross-fold checkpoint reuse')
    if not args.launch:
        plan = {'mode': 'plan_only_no_training', 'config': config,
                'jobs': commands(config, PROJECT.parents[3], PROJECT / 'outputs/FUTURE_RUN')}
        if args.plan_output:
            write_json(args.plan_output, plan)
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    run_dir = Path('/home/gmn/logs/JFSE/full') / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / 'logs').mkdir()
    output = PROJECT / 'outputs' / ('full_' + run_id)
    output.mkdir(parents=True, exist_ok=False)
    config['output'] = str(output)
    write_json(run_dir / 'config.json', config)
    snapshot(config, run_dir)
    shutil.copy2(__file__, run_dir / 'driver.py')
    write_json(run_dir / 'status.json', {'status': 'queued', 'created_at': now(), 'completed_jobs': 0})
    with (run_dir / 'master.log').open('w') as log:
        process = subprocess.Popen([str(GPU_PYTHON), '-u', '-B', str(run_dir / 'driver.py'), '--worker', str(run_dir)],
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    (run_dir / 'worker.pid').write_text(str(process.pid) + '\n')
    write_json(run_dir / 'launch.json', {'argv': sys.argv, 'worker_pid': process.pid,
               'driver_sha256': sha(run_dir / 'driver.py'), 'gpu_python': str(GPU_PYTHON),
               'evaluation_python': str(EVAL_PYTHON), 'launched_at': now()})
    print(json.dumps({'launched': True, 'pid': process.pid, 'log_directory': str(run_dir),
                      'output_directory': str(output)}, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
