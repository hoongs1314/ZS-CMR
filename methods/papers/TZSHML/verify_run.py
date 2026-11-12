import argparse,json
from pathlib import Path
import numpy as np
from run_fixed_fold import sha
p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--bits',type=int,required=True);p.add_argument('--fold',type=int,required=True);p.add_argument('--dataset',required=True);a=p.parse_args()
cfg=json.loads((a.run/'run.json').read_text());r=json.loads((a.run/'evaluation_v112/results.json').read_text())
assert (r['actual_bits'],r['fold'],r['dataset'],r['seed'])==(a.bits,a.fold,a.dataset+'_gzsl_v2',2024)
assert r['code_sha256']==sha(a.run/'codes.npz')
assert r['evaluator_sha256']==sha(Path(__file__).with_name('gzsl_metrics.py'))
assert all(sha(Path(f))==h for f,h in cfg['input_sha256'].items())
for d in ['I2T','T2I']:
 for scope in ['seen_semantics','unseen_semantics','pure_unseen','mixed_unseen_semantics']:
  assert np.isfinite(r['directions'][d][scope]['map_all'])
print('Verified',a.run)
