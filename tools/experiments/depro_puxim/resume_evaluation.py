"""从已保存特征重新评价连续检索；不训练、不恢复历史ITQ流程。"""
import argparse
import json
from pathlib import Path
from evaluation.evaluate_features import evaluate_run,sha

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--evaluation-output',type=Path,required=True)
    p.add_argument('--device',choices=['cuda:1','cpu'],default='cuda:1');a=p.parse_args()
    cfg=json.loads((a.output/'run.json').read_text());assert not cfg.get('smoke')
    assert sha(a.output/'model_delta.pt')==cfg['checkpoint_sha256']
    for file,expected in cfg['provenance']['sha256'].items():assert sha(file)==expected,file
    evaluate_run(a.output,Path('/home/gmn/datasets/processed')/(cfg['dataset']+'_gzsl_v2'),
                 cfg['dataset'],cfg['fold'],cfg['method'].replace('+ITQ',''),a.evaluation_output,a.device,cfg['seed'])
if __name__=='__main__':main()
