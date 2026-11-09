"""Unit smoke using a tiny substituted backbone; NOT a paper experiment."""
import argparse
import logging
from pathlib import Path
import tempfile
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from integration.runtime import activate, author_args, build, guard_updates, train_epoch

class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual=nn.Linear(3,16)
        self.text=nn.Embedding(100,16)
    def encode_image(self,x): return self.visual(x.mean((-1,-2)))
    def encode_text(self,x): return self.text(x).mean(1)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--method',required=True); opt=p.parse_args()
    torch.manual_seed(4); torch.set_num_threads(2)
    activate(opt.method)
    args=author_args(opt.method,'coco2017',8)
    args.nclass=args.n_classes=4; args.train_num=8; args.device='cpu'
    args.clip_path=args.preload='unused-test-only'; args.save_dir=tempfile.mkdtemp()
    args.batch_size=8; args.num_workers=0; args.pretrained=''
    if opt.method=='IDGH':
        from model.hash_model_a import IDGH
        IDGH.load_clip=lambda self,path:(16,Tiny())
    elif opt.method=='DPBE':
        from model.modelbase import Baseclip
        Baseclip.load_clip=lambda self,path:(16,Tiny())
    elif opt.method=='DDSPH':
        from model.modelbase import BaseBackbone
        BaseBackbone.load_model=lambda self,path:(16,Tiny())
    else:
        from models.base import BaseModel
        BaseModel.load_backbone=lambda self,**kw:(16,Tiny())
    images=torch.randn(8,3,8,8); text=torch.randint(0,100,(8,8))
    labels=torch.eye(4).repeat(2,1); labels[0,1]=1; labels[2,3]=1
    values=[images,text,labels,torch.arange(8)]
    if opt.method=='KDPH': values.insert(2,torch.zeros_like(text,dtype=torch.bool))
    loader=DataLoader(TensorDataset(*values),batch_size=8)
    trainer=build(opt.method,args,loader,logging.getLogger('test'))
    counters=guard_updates(trainer)
    before={n:p.detach().clone() for n,p in trainer.model.named_parameters()}
    for epoch in ([0,32] if opt.method=='IDGH' else [0,1]): train_epoch(opt.method,trainer,epoch)
    assert counters['optimizer_steps']>=2
    assert all(torch.isfinite(p).all() for p in trainer.model.parameters())
    assert any(not torch.equal(before[n],p) for n,p in trainer.model.named_parameters() if 'hash' in n)
    assert any(not torch.equal(before[n],p) for n,p in trainer.model.named_parameters() if 'visual' in n)
    trainer.model.eval(); assert not trainer.model.training
    if opt.method=='DPBE':
        trainer.sample()
        assert trainer.nn_weight_samples_i.shape[0]==args.valid_n_samples
        from train.DPBE.triplet_miner import get_matches_and_diffs
        matches,diffs=get_matches_and_diffs(labels)
        assert not (matches.bool() & diffs.bool()).any()
    else:
        with torch.no_grad():
            a=trainer.model.encode_image(images); b=trainer.model.encode_text(text)
            assert a.shape==b.shape==(8,8)
    print('PASS',opt.method,counters,'tiny-backbone unit smoke; not real-data training')

if __name__=='__main__': main()
