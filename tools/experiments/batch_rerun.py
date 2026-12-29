"""3090 双卡重跑：先检查，再按模型顺序派发独立实验；不覆盖旧输出。"""
import argparse
from tools.runtime.config import folds_for, PROTOCOL, MANIFEST_ID, manifest_id
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading

from tools.runtime.config import DATASETS, dataset_paths, settings
from tools.runtime.runner import parser, make_plan, check

METHODS = ('MSIH', 'MDVAE', 'DePro', 'PuXIM')


def write(path, value):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def run_worker(job):
    from tools.runtime.runner import main as train
    train(job['method'], job['args'])
    out = Path(job['output'])
    if job['method'] == 'MSIH':
        # 单实验入口已生成正式评分；批量入口仅验收，不重复创建评价目录。
        result = json.loads((out / 'evaluation/results.json').read_text(encoding='utf-8'))
        if not result.get('complete') or result.get('representation') != 'binary_hamming':
            raise ValueError('MSIH 正式评价尚未完成')
        for key in ('method', 'dataset', 'fold', 'seed', 'bits'):
            if result[key] != job[key]:
                raise ValueError('MSIH 结果身份不匹配: ' + key)
    else:
        from evaluation.api import sha
        result_path = out / ('evaluation/results.json' if job['method'] == 'MDVAE' else 'training/continuous/results.json')
        result = json.loads(result_path.read_text(encoding='utf-8'))
        if not result.get('complete') or result.get('stage') != 1:
            raise ValueError('连续检索阶段尚未完成')
        for k in ('dataset', 'fold', 'seed'):
            if result[k] != job[k]:
                raise ValueError('连续结果身份不匹配: ' + k)
        checkpoint = out / ('training/model.pt' if job['method'] == 'MDVAE' else 'training/model_delta.pt')
        reference = out / 'stage1_reference'
        reference.mkdir()
        folder = reference / f"{result['method']}_{job['dataset']}_fold{job['fold']}"
        folder.mkdir()
        shutil.copyfile(result_path, folder / 'results.json')
        provenance = {k: result[k] for k in ('method', 'dataset', 'fold', 'seed', 'source', 'feature_dimension')}
        provenance.update(splits=str(dataset_paths(job['dataset'])['splits']), training_sha256={str(checkpoint): sha(checkpoint)}, feature_sha256=result['input_sha256'])
        manifest = reference / 'manifest.json'
        write(manifest, dict(complete=True, jobs=[provenance]))
        bits = [b for b in job['posthoc_bits'] if b <= result['feature_dimension']]
        if not bits:
            raise ValueError('没有适用的 ITQ 码长')
        subprocess.run([sys.executable, '-B', '-u', '-m', 'tools.experiments.posthoc.run', '--manifest', str(manifest), '--output', str(out / 'itq'), '--folds', str(job['fold']), '--encoders', 'itq', '--bits', *map(str, bits), '--seed', str(job['seed']), '--device', 'cuda:0', '--execute'], check=True)
        if not json.loads((out / 'itq/results.json').read_text())['complete']:
            raise ValueError('ITQ 阶段尚未完成')
    if result.get('protocol') != PROTOCOL or result.get('manifest_id') != MANIFEST_ID:
        raise ValueError('批次产物的协议或发行签名不符')
    write(out / 'batch_complete.json', dict(complete=True, job=job))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol', choices=('v1','v2'), default=PROTOCOL)
    p.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    p.add_argument('--mode', choices=['plan', 'check', 'run'], default='plan')
    p.add_argument('--output', type=Path)
    p.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    p.add_argument('--datasets', nargs='+', choices=DATASETS, default=['mirflickr', 'coco2017', 'nuswide'])
    p.add_argument('--folds', nargs='+', type=int, choices=(1,2,3,4), default=None)
    p.add_argument('--bits', nargs='+', type=int, choices=[16, 32, 64, 128], default=[16, 32, 64, 128])
    p.add_argument('--gpus', nargs='+', type=int, choices=[0, 1], default=[0, 1])
    a = p.parse_args()
    if a.worker:
        run_worker(json.loads(a.worker.read_text(encoding='utf-8')))
        return
    if a.output is None:
        p.error('--output 必须指定新的独立目录')
    for name in ('methods', 'datasets', 'folds', 'bits', 'gpus'):
        values = getattr(a, name)
        if values is not None and len(values) != len(set(values)):
            p.error(name + ' 有重复项')
    output = a.output.expanduser().resolve()
    jobs, errors = [], set()
    for method in a.methods:
        for ds in a.datasets:
            for fold in folds_for(ds, a.folds, protocol=a.protocol):
                for bits in (a.bits if method == 'MSIH' else [None]):
                    name = f'{method}_{ds}_f{fold}_s2026' + (f'_b{bits}' if bits else '')
                    dest = output / name
                    argv = ['--protocol', a.protocol, '--mode', 'train', '--dataset', ds, '--fold', str(fold), '--seed', '2026', '--device', 'cuda:0', '--output', str(dest)]
                    if bits: argv += ['--bits', str(bits)]
                    plan = make_plan(method, parser(method).parse_args(argv))
                    errors.update(check(plan))
                    jobs.append(dict(id=name, method=method, dataset=ds, fold=fold, seed=2026, bits=bits, posthoc_bits=a.bits, args=argv, output=str(dest), plan=plan))
    report = dict(protocol=a.protocol, manifest_id=manifest_id(a.protocol), status='blocked' if errors else 'resources_present', jobs=jobs, resource_errors=sorted(errors), gpus=a.gpus)
    if a.mode in ('check', 'run') and not errors:
        from tools.data_access.fixed_splits import validate_splits
        for ds in a.datasets:
            validate_splits(dataset_paths(ds, protocol=a.protocol)['splits'], ds, protocol=a.protocol)
    if a.mode != 'run' or errors:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if errors and a.mode != 'plan': raise SystemExit(2)
        return
    # 仅当前进程拥有该目录；重复启动会失败，不自动覆盖或跳过残缺实验。
    output.mkdir(parents=True, exist_ok=False)
    root = settings()['root']
    report['git_commit'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    report['git_status'] = subprocess.check_output(['git', 'status', '--porcelain'], cwd=root, text=True)
    report['source_sha256'] = {str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest() for top in ('tools', 'methods', 'evaluation') for f in (root / top).rglob('*.py')}
    write(output / 'batch_plan.json', report)
    with (output / 'environment.txt').open('w') as log:
        subprocess.run([sys.executable, '-m', 'pip', 'freeze'], stdout=log, check=True)
        subprocess.run(['nvidia-smi'], stdout=log, check=True)
    state = {j['id']: dict(status='pending') for j in jobs}
    lock, stopped = threading.Lock(), threading.Event()
    def update(job, **value):
        with lock:
            state[job['id']].update(value)
            write(output / 'batch_status.json', state)
    def consume(gpu, tasks):
        while not stopped.is_set():
            try: job = tasks.get_nowait()
            except queue.Empty: return
            file = output / (job['id'] + '.json')
            write(file, job)
            env = os.environ.copy()
            env.update(ZS_CMR_PROTOCOL=a.protocol, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(root), OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
            update(job, status='running', physical_gpu=gpu)
            with (output / (job['id'] + '.log')).open('w', encoding='utf-8') as log:
                code = subprocess.call([sys.executable, '-B', '-u', '-m', 'tools.experiments.batch_rerun', '--worker', str(file)], cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
            if not code and not (Path(job['output']) / 'batch_complete.json').is_file():
                code = 3
            if code: stopped.set()
            update(job, status='failed' if code else 'complete', returncode=code)
    write(output / 'batch_status.json', state)
    for method in a.methods:
        tasks = queue.Queue()
        for job in jobs:
            if job['method'] == method: tasks.put(job)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(a.gpus)) as pool:
            futures = [pool.submit(consume, gpu, tasks) for gpu in a.gpus]
            for future in futures: future.result()
        if stopped.is_set(): raise SystemExit(1)
    write(output / 'complete.json', dict(complete=True, count=len(jobs)))


if __name__ == '__main__':
    main()
