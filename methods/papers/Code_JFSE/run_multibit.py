"""JFSE-RH 多码长实验：复用连续表示；默认只读计划，--launch 才编码和评价。"""
# v1.1 重评只调用本项目指标模块，跳过模型构建与训练；历史入口保持原样。
import sys as _v11_sys
if '--reevaluate-v11' in _v11_sys.argv:
    from pathlib import Path as _v11_Path
    import runpy as _v11_runpy
    _v11_sys.argv.remove('--reevaluate-v11')
    _v11_runpy.run_path(str(_v11_Path(__file__).with_name('reevaluate_v11.py')), run_name='__main__')
    raise SystemExit(0)

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import traceback
import zipfile

import numpy as np

from run_full_experiments import DATASETS, EVAL_PYTHON, read_json, sha, write_json

PROJECT = Path(__file__).resolve().parent
DEFAULT_SOURCE = Path('/home/gmn/logs/JFSE/full/20261106T111158_853269Z')
BITS = (8, 16, 32, 64, 128)
KEYS = tuple(s + '_' + m for s in ('query', 'gallery') for m in ('image', 'text'))


def now():
    return datetime.now(timezone.utc).isoformat()


def array_header(archive, key):
    # 计划模式只读 NPZ 头部；避免为预览解压整套连续特征。
    with archive.open(key + '.npy') as stream:
        version = np.lib.format.read_magic(stream)
        reader = { (1, 0): np.lib.format.read_array_header_1_0,
                   (2, 0): np.lib.format.read_array_header_2_0 }[version]
        shape, _, dtype = reader(stream)
        return shape, dtype


def make_plan(source_run, bits):
    source_run = source_run.resolve()
    status = read_json(source_run / 'status.json')
    config = read_json(source_run / 'config.json')
    assert status['status'] == 'complete' and status['completed_jobs'] == 9
    assert set(config['datasets']) == set(DATASETS)
    assert EVAL_PYTHON.is_file(), str(EVAL_PYTHON)
    sources, signatures = [], {}

    def remember(path):
        path = Path(path).resolve()
        digest = sha(path)
        signatures[str(path)] = digest
        return digest

    remember(source_run / 'config.json')
    remember(source_run / 'status.json')
    for dataset, (count, classes) in DATASETS.items():
        paths = config['datasets'][dataset]
        splits = Path(paths['splits'])
        for filename, digest in paths['split_sha256'].items():
            assert remember(splits / filename) == digest, str(splits / filename)
        labels = np.load(splits / 'labels_task.npy', allow_pickle=False)
        assert labels.shape[1] == classes
        for fold in (1, 2, 3):
            name = '%s_fold%d' % (dataset, fold)
            folder = Path(config['output']) / name
            record = read_json(folder / 'run.json')
            assert record['mode'] == 'train' and record['dataset'] == dataset and record['fold'] == fold
            assert record['method'] == 'JFSE + shared random-hyperplane hash'
            for key in ('bits', 'hash_seed', 'seed', 'epochs'):
                assert record[key] == config[key], (name, key)
            assert record['split_sha256'] == paths['split_sha256']
            assert record['steps'] == config['epochs'] * int(np.ceil(5000 / config['batch_size']))
            codes = folder / 'codes.npz'
            with np.load(splits / ('fold_%d.npz' % fold)) as indices, np.load(codes) as data:
                for subset, n in (('query', 4000), ('gallery', count - 4000)):
                    rows = data[subset + '_rows']
                    assert rows.shape == (n,) and np.array_equal(rows, indices[subset])
                assert len(indices['train']) == 5000
                assert not labels[indices['train']][:, indices['unseen_columns']].any()
            with zipfile.ZipFile(codes) as archive:
                for key in KEYS:
                    n = 4000 if key.startswith('query') else count - 4000
                    assert array_header(archive, key + '_embeddings') == ((n, 512), np.dtype('float32'))
                    assert array_header(archive, key + '_codes') == ((n, config['bits']), np.dtype('int8'))
            projection = np.load(folder / 'hash_projection.npy', allow_pickle=False)
            expected = np.random.RandomState(config['hash_seed']).normal(size=(512, config['bits'])).astype(np.float32)
            assert np.array_equal(projection, expected), name
            metrics = read_json(folder / 'metrics.json')
            validate_metrics(metrics, fold, count)
            for filename in ('run.json', 'codes.npz', 'hash_projection.npy', 'metrics.json'):
                remember(folder / filename)
            sources.append(dict(name=name, dataset=dataset, fold=fold, samples=count,
                                codes=str(codes), splits=str(splits), source_bits=config['bits'],
                                metrics=str(folder / 'metrics.json'), hash_seed=config['hash_seed'],
                                run_record=str(folder / 'run.json'), checkpoint=str(folder / 'model')))
    return dict(mode='plan_only_no_encoding_or_evaluation', source_run=str(source_run), bits=list(bits),
                project=str(PROJECT), method='JFSE + shared random-hyperplane hash',
                training='reuse completed JFSE embeddings; no optimizer or checkpoint updates',
                projection='independent RandomState(hash_seed).normal((512, bits)); not prefix truncation',
                evaluation_device='CPU; existing NumPy evaluator; two BLAS threads',
                source_bits=config['bits'], hash_seed=config['hash_seed'],
                total_jobs=len(sources) * len(bits),
                encoding_jobs=len(sources) * sum(b != config['bits'] for b in bits),
                reused_jobs=len(sources) * sum(b == config['bits'] for b in bits),
                sources=sources, input_sha256=signatures)


def validate_metrics(metrics, fold, count):
    assert metrics['fold'] == fold and not metrics['smoke']
    assert metrics['query_count'] == 4000 and metrics['gallery_count'] == count - 4000
    assert metrics['metric'] == 'MAP@50; AP denominator=min(all relevant gallery items,50); zero relevance=0'
    for direction in ('image_to_text', 'text_to_image'):
        scores = metrics['hamming'][direction]
        assert scores['overall']['queries'] == 4000
        for value in scores.values():
            if value['queries']:
                assert value['map'] is not None and np.isfinite(value['map']) and 0 <= value['map'] <= 1
            else:
                assert value['map'] is None


def rehash(embeddings, bits, seed):
    """严格沿用 run_gzsl.py 的全矩阵 float32 点积和 >0 阈值。"""
    projection = np.random.RandomState(seed).normal(size=(512, bits)).astype(np.float32)
    codes = {s + '_rows': np.asarray(embeddings[s + '_rows']) for s in ('query', 'gallery')}
    for key in KEYS:
        values = embeddings[key + '_embeddings']
        subset = key.split('_')[0]
        assert values.shape == (len(codes[subset + '_rows']), 512)
        assert values.dtype == np.float32 and np.isfinite(values).all()
        scores = values.dot(projection)
        assert np.isfinite(scores).all()
        codes[key + '_codes'] = np.where(scores > 0, 1, -1).astype(np.int8)
    return codes, projection


def summarize(run_dir, results, expected):
    rows, groups = [], {}
    for result in results:
        for direction, scores in result['metrics']['hamming'].items():
            for group, value in scores.items():
                key = (result['dataset'], result['bits'], direction, group)
                rows.append([*key[:2], result['fold'], direction, group, value['map'], value['queries'], result['origin']])
                groups.setdefault(key, []).append(value['map'])
    for (dataset, bits, direction, group), values in groups.items():
        if len(values) == 3:
            mean = sum(values) / 3 if all(v is not None for v in values) else None
            rows.append([dataset, bits, 'mean_3_folds', direction, group, mean, '', 'equal_fold_mean'])
    with (run_dir / 'summary.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['dataset', 'bits', 'fold', 'direction', 'query_group', 'MAP@50', 'queries', 'origin'])
        writer.writerows(rows)
    write_json(run_dir / 'results.json', dict(completed_jobs=len(results), expected_jobs=expected, results=results))


def snapshot(run_dir):
    paths = {'ZS-CMR/methods/papers/Code_JFSE/run_multibit.py': PROJECT / 'run_multibit.py',
             'ZS-CMR/methods/papers/Code_JFSE/run_full_experiments.py': PROJECT / 'run_full_experiments.py',
             'ZS-CMR/methods/papers/MSIH/gzsl_metrics.py': PROJECT.parent / 'MSIH/gzsl_metrics.py',
             'ZS-CMR/evaluation/legacy/evaluate_codes_legacy.py': PROJECT.parents[2] / 'evaluation/legacy/evaluate_codes_legacy.py'}
    hashes = {}
    for name, source in paths.items():
        dest = run_dir / 'source' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
        hashes[name] = sha(dest)
    write_json(run_dir / 'source_sha256.json', hashes)


def worker(run_dir):
    import fcntl
    plan = read_json(run_dir / 'config.json')
    state = dict(status='starting', pid=os.getpid(), started_at=now(), completed_jobs=0,
                 expected_jobs=plan['total_jobs'], training=False)
    child = None
    lock = None

    def event(kind, **details):
        value = dict(time=now(), event=kind, **details)
        with (run_dir / 'events.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(value, ensure_ascii=False) + '\n')
        print(json.dumps(value, ensure_ascii=False), flush=True)

    def stop(signum, frame):
        raise KeyboardInterrupt('received signal %d' % signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        lock = (Path(plan['project']) / '.multibit.lock').open('a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name, digest in plan['input_sha256'].items():
            assert sha(name) == digest, '输入发生变化: ' + name
        for name, digest in read_json(run_dir / 'source_sha256.json').items():
            assert sha(run_dir / 'source' / name) == digest, name
        evaluator = run_dir / 'source/ZS-CMR/evaluation/legacy/evaluate_codes_legacy.py'
        results = []
        for source in plan['sources']:
            state.update(status='running', stage=source['name'] + '_validate_source')
            write_json(run_dir / 'status.json', state)
            with np.load(source['codes'], allow_pickle=False) as original:
                embeddings = {k: original[k] for k in ['query_rows', 'gallery_rows'] + [k + '_embeddings' for k in KEYS]}
                # 完整复算原码长，确认新入口与原编码一致，再处理其他码长。
                reference, _ = rehash(embeddings, source['source_bits'], source['hash_seed'])
                for key in KEYS:
                    assert np.array_equal(reference[key + '_codes'], original[key + '_codes']), key
            event('source_codes_verified', source=source['name'], bits=source['source_bits'])
            for bits in plan['bits']:
                name = source['name'] + '_%dbit' % bits
                state.update(stage=name, stage_started_at=now())
                write_json(run_dir / 'status.json', state)
                event('stage_start', name=name)
                if bits == source['source_bits']:
                    metrics = read_json(source['metrics'])
                    origin, output = 'reused_existing', str(Path(source['codes']).parent)
                else:
                    folder = Path(plan['output']) / name
                    folder.mkdir(exist_ok=False)
                    codes, projection = rehash(embeddings, bits, source['hash_seed'])
                    np.savez(folder / 'codes.npz', **codes)
                    np.save(folder / 'hash_projection.npy', projection)
                    record = dict(method=plan['method'], mode='rehash_only', dataset=source['dataset'],
                                  fold=source['fold'], bits=bits, hash_seed=source['hash_seed'],
                                  source_run=source['run_record'], source_checkpoint=source['checkpoint'],
                                  source_codes=source['codes'], source_sha256=plan['input_sha256'][source['codes']],
                                  training=False, embedding_dimension=512, projection=plan['projection'],
                                  threshold='>0 => +1; otherwise -1', created_at=now())
                    write_json(folder / 'run.json', record)
                    command = [str(EVAL_PYTHON), '-u', '-B', str(evaluator), '--codes', str(folder / 'codes.npz'),
                               '--splits', source['splits'], '--fold', str(source['fold']),
                               '--output', str(folder / 'metrics.json')]
                    event('evaluation_start', name=name, command=command)
                    with (run_dir / 'logs' / (name + '.log')).open('w') as stream:
                        stream.write(json.dumps(dict(started_at=now(), command=command)) + '\n')
                        stream.flush()
                        child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                                 env=dict(os.environ, OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2'))
                        state['child_pid'] = child.pid
                        write_json(run_dir / 'status.json', state)
                        code = child.wait()
                        stream.write(json.dumps(dict(finished_at=now(), exit_code=code)) + '\n')
                    child = None
                    state.pop('child_pid', None)
                    event('evaluation_end', name=name, exit_code=code)
                    if code:
                        raise RuntimeError('%s evaluation failed: %d' % (name, code))
                    metrics = read_json(folder / 'metrics.json')
                    origin, output = 'encoded_from_existing_embeddings', str(folder)
                validate_metrics(metrics, source['fold'], source['samples'])
                results.append(dict(dataset=source['dataset'], fold=source['fold'], bits=bits,
                                    origin=origin, output=output, metrics=metrics))
                summarize(run_dir, results, plan['total_jobs'])
                state['completed_jobs'] = len(results)
                write_json(run_dir / 'status.json', state)
                event('stage_end', name=name, origin=origin, exit_code=0)
            del embeddings
        state['status'] = 'complete'
        event('complete', completed_jobs=len(results))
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
        state.pop('child_pid', None)
        state['finished_at'] = now()
        write_json(run_dir / 'status.json', state)
        if lock is not None:
            lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--plan', action='store_true')
    mode.add_argument('--launch', action='store_true', help='后台启动编码和评价，不训练')
    mode.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--source-run', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--bits', type=int, nargs='+', choices=BITS, default=list(BITS))
    parser.add_argument('--plan-output', type=Path)
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker.resolve())
    if len(set(args.bits)) != len(args.bits):
        parser.error('--bits 不可重复')
    plan = make_plan(args.source_run, args.bits)
    if not args.launch:
        if args.plan_output:
            if args.plan_output.exists():
                parser.error('--plan-output 已存在，请使用新路径')
            write_json(args.plan_output, plan)
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    run_dir = Path('/home/gmn/logs/JFSE/multibit') / stamp
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / 'logs').mkdir()
    output = PROJECT / 'outputs' / ('multibit_' + stamp)
    output.mkdir(parents=True, exist_ok=False)
    plan.update(mode='encode_and_evaluate_no_training', output=str(output), created_at=now())
    write_json(run_dir / 'config.json', plan)
    snapshot(run_dir)
    write_json(run_dir / 'status.json', dict(status='queued', completed_jobs=0, expected_jobs=plan['total_jobs']))
    with (run_dir / 'master.log').open('w') as stream:
        command = [str(EVAL_PYTHON), '-u', '-B', str(run_dir / 'source/ZS-CMR/methods/papers/Code_JFSE/run_multibit.py'),
                   '--worker', str(run_dir)]
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True,
                                   env=dict(os.environ, OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2'))
    (run_dir / 'worker.pid').write_text(str(process.pid) + '\n')
    write_json(run_dir / 'launch.json', dict(argv=sys.argv, command=command, pid=process.pid, time=now()))
    print(json.dumps(dict(launched=True, training=False, pid=process.pid, logs=str(run_dir), output=str(output)), indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
