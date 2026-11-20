"""NUS-WIDE/COCO2017 连续阶段1正式批次；独立回执防止重复启动。"""
import sys
from pathlib import Path as _RuntimePath

sys.path.insert(
	0, str(
		next(p for p in _RuntimePath(__file__).resolve().parents if (p / '零样本跨模态检索固定实验指导方案.md').is_file())
		)
	)
from tools.runtime.config import settings
import datetime
import json
import os
import subprocess

root = (settings()['root'] / 'methods/papers/MDVAE')
receipt = root / 'runs/continuous_two_datasets_launch.json'
receipt.parent.mkdir(parents = True, exist_ok = True)
assert not receipt.exists(), '该批次已启动，请先核对既有回执和日志'
stamp = datetime.datetime.now().strftime('%Y%m%dT%H%M%S_%f')
log = root / 'logs' / f'continuous_two_{stamp}.log'
log.parent.mkdir(parents = True, exist_ok = True)
args = [
	'--mode', 'full', '--epochs', '50', '--datasets', 'nuswide', 'coco2017',
	'--folds', '1', '2', '3', '--device', settings()['device']
]
python = os.environ.get('ZS_CMR_TRAIN_PYTHON', sys.executable)
subprocess.run([python, '-B', 'run_experiments.py', *args, '--plan'], cwd = root, check = True)
env = os.environ.copy();
env.update(OMP_NUM_THREADS = '2', OPENBLAS_NUM_THREADS = '2', MKL_NUM_THREADS = '2', PYTHONUNBUFFERED = '1')
command = ['taskset', '-c', '30,31', 'bash', 'run_three_datasets.sh', *args]
with log.open('w') as stream:
	child = subprocess.Popen(
		command, cwd = root, env = env, stdout = stream, stderr = subprocess.STDOUT,
		stdin = subprocess.DEVNULL, start_new_session = True
		)
record = dict(
	pid = child.pid, log = str(log), command = command, started_at = datetime.datetime.now().isoformat(),
	budget_note = '50 epochs is an adaptation budget, not a verified paper epoch count'
	)
receipt.write_text(json.dumps(record, indent = 2));
print(json.dumps(record))
