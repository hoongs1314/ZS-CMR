"""本次获准验证的后台启动器；只启动一次，重复执行会因回执存在而停止。"""
import datetime
import json
from pathlib import Path
import subprocess
import os
root=Path('/home/gmn/codes/ZS-CMR/methods/papers/MDVAE')
receipt=root/'validation_launch.json'
assert not receipt.exists(),'已启动过，请先检查既有日志，不重复启动'
stamp=datetime.datetime.now().strftime('%Y%m%dT%H%M%S_%f')
log=Path('/home/gmn/logs/MDVAE')/f'validation_{stamp}.log';log.parent.mkdir(parents=True,exist_ok=True)
env=os.environ.copy();env.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1')
command=['taskset','-c','30,31','bash','run_three_datasets.sh','--mode','verify','--hash-bits','64']
with log.open('w') as stream:
    child=subprocess.Popen(command,cwd=root,env=env,stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
record=dict(pid=child.pid,log=str(log),command=command,started_at=datetime.datetime.now().isoformat())
receipt.write_text(json.dumps(record,indent=2));print(json.dumps(record))
