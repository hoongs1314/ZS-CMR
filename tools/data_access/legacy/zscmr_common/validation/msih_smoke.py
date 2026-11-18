import gc
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import torch

sys.path.insert(0,'/home/gmn/codes/ZS-CMR/MSIH')
from main_gzsl import model_config, make_models, train_epoch
from gzsl_data import FeatureDataset
from trainer.trainer_g_folder import Trainer
from torch.utils.data import DataLoader

torch.set_num_threads(2)
torch.cuda.set_device(0)
reports=[]
for dataset,source_name in [('nuswide','nuswide'),('coco2017','coco')]:
    split_dir=Path('/home/gmn/datasets/processed')/(dataset+'_splits')
    labels=np.load(split_dir/'labels_task.npy')
    rows=np.load(split_dir/'fold_1.npz')['train'][:2]
    data=FeatureDataset(Path('/home/gmn/datasets/features')/(dataset+'_clip_heads'),rows,labels)
    config=model_config(source_name,SimpleNamespace(bits=16,epochs=1,device='cuda:0'))
    checkpoint=Path('/home/gmn/codes/ZS-CMR/MSIH/runs/full_experiment')/(dataset+'_fold1_16bit')/'last.pt'
    state=torch.load(checkpoint,map_location='cpu')
    assert state['fold']==1
    import hashlib
    assert state['fingerprint']['fold']==hashlib.sha256((split_dir/'fold_1.npz').read_bytes()).hexdigest()
    models=make_models(config,state['masks'])
    trainer=Trainer.__new__(Trainer)
    trainer.args=config
    optimizers=[torch.optim.Adam(model.parameters(),lr=config.LR) for model in models]
    loss=train_epoch(trainer,models,DataLoader(data,batch_size=2),optimizers)
    assert np.isfinite(loss)
    shapes=[]
    for model,key in zip(models,[0,1]):
        model.eval()
        with torch.no_grad():
            heads=torch.stack([data[i][key] for i in range(2)]).to('cuda:0')
            glob=torch.stack([data[i][key+2] for i in range(2)]).to('cuda:0')
            code=model(heads,glob)[0]
        assert tuple(code.shape)==(2,16) and torch.isfinite(code).all()
        shapes.append(list(code.shape))
    reports.append({'dataset':dataset,'device':'cuda:0','train_rows':rows.tolist(),
        'actual_training_loss':loss,'inference_shapes':shapes,
        'mask_source':str(checkpoint),
        'scope':'one real batch optimizer step with native mixup/loss; verified same-fold saved D3 masks reused; no benchmark result'})
    del trainer,models,optimizers,data
    gc.collect(); torch.cuda.empty_cache()
print(json.dumps(reports),flush=True)
