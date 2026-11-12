"""仅MIRFlickr三折串行补实验；部署和执行均须另获服务器授权。"""
import argparse,datetime,json,os,subprocess,sys
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--execute',action='store_true');p.add_argument('--stage-timeout-hours',type=float,default=2);a=p.parse_args()
 root=Path(__file__).resolve().parent
 plan=dict(dataset='mirflickr',folds=[1,2,3],epochs=50,seed=2024,device='cuda:1',cpu_threads=2,hash_bits=[8,16,32,64,128],stage_timeout_hours=a.stage_timeout_hours,training_jobs=3,score_jobs=15,output_parent=str(root/'outputs'),continuous_evaluation='not scheduled',supplementary_4_2='not scheduled')
 print(json.dumps(plan,ensure_ascii=False,indent=2),flush=True)
 if not a.execute:return
 assert a.stage_timeout_hours>0
 assert root==Path('/home/gmn/codes/ZS-CMR/methods/papers/MDVAE')
 # 保持物理GPU编号；不通过可见性变量改变设备映射。
 assert not os.environ.get('CUDA_VISIBLE_DEVICES'),'先确认外部设备映射，不能静默切换显卡'
 from data_gzsl import preflight
 stamp=datetime.datetime.now().strftime('%Y%m%dT%H%M%S_%f');out=root/'outputs'/f'v112_mirflickr_{stamp}';out.mkdir(parents=True,exist_ok=False)
 logs=out/'logs';logs.mkdir();(out/'plan.json').write_text(json.dumps(plan,indent=2))
 # 只校验MIR输入一次，不重复扫描NUS/COCO；保持原有样本ID与特征签名检查。
 preflight(out/'inputs.json',datasets=['mirflickr'])
 env=os.environ.copy();env.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1',XDG_CACHE_HOME=str(out/'cache'),CUDA_CACHE_PATH=str(out/'cache'/'cuda'),TORCH_HOME=str(out/'cache'/'torch'))
 completed=[]
 for fold in [1,2,3]:
  target=out/f'mirflickr_fold{fold}'
  commands=[['train_gzsl.py','--dataset','mirflickr','--fold',str(fold),'--epochs','50','--seed','2024','--latent','64','--batch-size','64','--device','cuda:1','--output',str(target)],['evaluate_v112.py','--run',str(target),'--device','cuda:1']]
  for stage,cmd in zip(['train_encode','evaluate'],commands):
   with (logs/f'fold{fold}_{stage}.log').open('w',buffering=1) as stream:
    stream.write(json.dumps([sys.executable,'-u','-B',*cmd])+'\n')
    # 超时仅结束此启动器创建的阶段子进程；保留现场，不自动重试或继续下一折。
    result=subprocess.run([sys.executable,'-u','-B',*cmd],cwd=root,env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=a.stage_timeout_hours*3600)
    stream.write(f'EXIT_STATUS {result.returncode}\n');assert result.returncode==0,(fold,stage)
  training=json.loads((target/'training_report.json').read_text());metrics=json.loads((target/'evaluation_v112/results.json').read_text())
  assert training['complete'] and training['epochs']==50 and training['train_samples']==5000 and training['checkpoint_reload_exact']
  assert metrics['complete'] and metrics['jobs']==5
  completed.append(dict(fold=fold,output=str(target),training=training,metrics=metrics))
  (out/'results.json').write_text(json.dumps(dict(complete=len(completed)==3,guide_version='1.1.2',runs=completed),ensure_ascii=False))
 print(str(out),flush=True)
if __name__=='__main__':main()
