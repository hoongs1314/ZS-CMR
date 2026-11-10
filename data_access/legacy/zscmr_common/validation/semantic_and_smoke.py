"""冻结 CLIP 类别文本语义，以及 MSIH 两个真实样本的前向/反向自检。"""
import gc
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.io import savemat
import torch

root = Path('/home/gmn/codes/ZS-CMR/MSIH')
sys.path.insert(0, str(root / 'feature_prep'))
from extract_msih_features import load_encoder, tokenize, sha256, WEIGHT_SHA
from vendor_clip.simple_tokenizer import SimpleTokenizer

torch.set_num_threads(2)
torch.cuda.set_device(0)
device = 'cuda:0'
checkpoint = root / 'feature_prep/weights/ViT-B-16.pt'
assert sha256(checkpoint) == WEIGHT_SHA
encoder = load_encoder(checkpoint, device)
tokenizer = SimpleTokenizer()
for dataset in ['nuswide', 'coco2017']:
    splits = Path('/home/gmn/datasets/processed') / (dataset + '_gzsl_v2')
    classes = json.loads((splits / 'classes.json').read_text())
    prompts = ['a photo of a ' + c['name'] + '.' for c in classes['columns']]
    tokens, truncated = tokenize(prompts, tokenizer)
    assert not any(truncated)
    with torch.no_grad():
        values = encoder.encode_text(tokens.to(device)).float().cpu().numpy()
    assert values.shape == (len(prompts),512) and np.isfinite(values).all()
    out = Path('/home/gmn/datasets/processed') / (dataset + '_zscmr_class_semantics_v1')
    out.mkdir(exist_ok=False)
    np.save(out/'class_semantics.npy', values)
    savemat(out/'class_semantics.mat', {'class_semantics':values})
    (out/'metadata.json').write_text(json.dumps({'class_names':[c['name'] for c in classes['columns']],
        'prompts':prompts, 'weight_sha256':WEIGHT_SHA, 'classes_sha256':sha256(splits/'classes.json'),
        'device':device, 'model':'OpenAI CLIP ViT-B/16', 'normalization':'none',
        'dtype':'float32', 'source':'class names only; no sample labels used for fitting',
        'sha256':sha256(out/'class_semantics.npy')}, indent=2))
    print(dataset, 'class semantics', list(values.shape), flush=True)
del encoder
gc.collect()
torch.cuda.empty_cache()

sys.path.insert(0, str(root))
from main_gzsl import model_config, make_models
from gzsl_data import FeatureDataset
reports=[]
for dataset, source_name in [('nuswide','nuswide'), ('coco2017','coco')]:
    splits=Path('/home/gmn/datasets/processed')/(dataset+'_gzsl_v2')
    labels=np.load(splits/'labels_task.npy')
    rows=np.load(splits/'fold_1.npz')['train'][:2]
    data=FeatureDataset(Path('/home/gmn/datasets/features')/(dataset+'_msih_v1'),rows,labels)
    batch=[torch.stack([data[i][k] for i in range(2)]).to(device) for k in range(4)]
    config=model_config(source_name,SimpleNamespace(bits=16,epochs=1,device=device))
    models=make_models(config)
    losses=[]
    for model,heads,global_feat in zip(models,batch[:2],batch[2:]):
        model.train()
        code=model(heads,global_feat)[0]
        assert code.shape == (2,16) and torch.isfinite(code).all()
        loss=code.square().mean()
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        losses.append(float(loss.detach()))
    reports.append({'dataset':dataset,'device':device,'real_train_rows':rows.tolist(),
                    'code_shape':[2,16],'finite_forward_backward':True,'diagnostic_losses':losses,
                    'scope':'interface smoke only; not full D3 selection or training; no optimizer update'})
    del models,batch
    gc.collect()
    torch.cuda.empty_cache()
print(json.dumps(reports),flush=True)
