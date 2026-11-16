"""MDVAE阶段1：直接评价64维不变语义均值，采用当前四口径完整库评分。"""
import argparse
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from evaluation.evaluate_features import evaluate_run

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path);p.add_argument('--device',choices=['cuda:1','cpu'],default='cuda:1')
    a=p.parse_args();cfg=json.loads((a.run/'config.json').read_text())
    evaluate_run(a.run/'embeddings.npz',Path('/home/gmn/datasets/processed')/(cfg['dataset']+'_gzsl_v2'),
                 cfg['dataset'],cfg['fold'],'MDVAE',a.output or a.run/'continuous_v113',a.device,cfg['seed'])
if __name__=='__main__':main()
