"""JFSE 固定协议 全折 PyTorch 入口；原 TensorFlow 文件仅保留作实现对照。"""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler
from torch_model import JFSE
from evaluation.api import sha


def run(args):
    report = json.loads((args.data / 'report.json').read_text())
    assert report['status'] == 'complete'
    image = np.load(args.data / 'image.npy', mmap_mode='r')
    text = np.load(args.data / 'text.npy', mmap_mode='r')
    labels = np.load(args.data / 'labels.npy')
    rows = np.load(args.data / 'row_indices.npy')
    from tools.runtime.config import split_dir
    from tools.data_access.fixed_splits import fixed_split
    ds = report["dataset"]
    y, fold = fixed_split(split_dir(ds),ds,args.fold)
    if not np.array_equal(rows,np.sort(fold["eligible"])) or not np.array_equal(labels,y[rows]):
        raise ValueError("JFSE 缓存行或监督与固定划分不符")
    indices = {k: np.searchsorted(rows, fold[k]) for k in ('train', 'query', 'gallery','excluded') if k in fold}
    for k, v in indices.items(): assert np.array_equal(rows[v], fold[k])
    semantics = np.load(args.semantics / 'class_semantics.npy')
    assert semantics.shape == (labels.shape[1], 512)
    unseen_columns = fold['unseen_columns'].astype(np.int64)
    train = indices['train']
    assert not labels[train][:, unseen_columns].any()
    assert image.shape == text.shape == (len(rows), 512)
    if args.mode == 'check': return
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=False)
    rng, unseen_rng = np.random.RandomState(args.seed), np.random.RandomState(args.seed + 1)
    sx, st = MinMaxScaler().fit(image[train]), MinMaxScaler().fit(text[train])
    sample_attrs = labels[train].astype(np.float32) @ semantics / labels[train].sum(1, keepdims=True)
    sa = MinMaxScaler().fit(sample_attrs)
    unseen_attrs = sa.transform(semantics[unseen_columns]).astype(np.float32)
    unseen_labels = np.eye(labels.shape[1], dtype=np.int32)[unseen_columns]
    model = JFSE().to(args.device)
    optimizers = model.optimizers()
    tensor = lambda x: torch.as_tensor(x, dtype=torch.float32, device=args.device)
    epochs = 1 if args.mode == 'smoke' else args.epochs
    history = []
    for epoch in range(epochs):
        for start in range(0, len(train), args.batch_size):
            local = np.arange(start, min(start + args.batch_size, len(train)))
            batch = train[local]
            count = args.unseen_batch_size or len(batch)
            selected = unseen_rng.randint(len(unseen_columns), size=count)
            inputs = dict(real=[tensor(sx.transform(image[batch])), tensor(st.transform(text[batch]))],
                attrs=tensor(sa.transform(sample_attrs[local])), labels=tensor(labels[batch]),
                noise=[tensor(rng.normal(size=(len(batch), 300))) for _ in range(2)],
                unseen_attrs=tensor(unseen_attrs[selected]), unseen_labels=tensor(unseen_labels[selected]),
                unseen_noise=[tensor(unseen_rng.normal(size=(count, 300))) for _ in range(2)],
                reversal=2 / (1 + np.exp(-10 * epoch / args.epochs)) - 1,
                beta=args.beta_da, gamma=args.gamma_adv, cycle=args.lambda_cyc)
            losses, components = model.step(inputs, optimizers)
            entry = dict(epoch=epoch, batch=start, losses=losses, components=components)
            history.append(entry)
            print(json.dumps(entry), flush=True)
            if args.mode == 'smoke': break
    model.eval()
    checkpoint = args.output / 'model.pt'
    torch.save(dict(model=model.state_dict(), optimizers={k: v.state_dict() for k,v in optimizers.items()},
                    config=dict(dimension=512, noise=300, hidden=4096)), checkpoint)
    restored = JFSE().to(args.device)
    restored.load_state_dict(torch.load(checkpoint, map_location=args.device)['model'])
    restored.eval()
    with torch.no_grad():
        probe = tensor(sx.transform(image[train[:8]]))
        assert torch.equal(model.encode(probe, 'image'), restored.encode(probe, 'image'))
    del restored
    embeddings = {}
    with torch.inference_mode():
        for subset in indices:
            chosen = indices[subset]
            if args.mode == 'smoke': chosen = chosen[:8 if subset == 'query' else 64]
            embeddings[subset + '_rows'] = rows[chosen]
            for modality, values, scaler in [('image',image,sx),('text',text,st)]:
                parts = [model.encode(tensor(scaler.transform(values[chosen[i:i+256]])), modality).cpu().numpy() for i in range(0,len(chosen),256)]
                value = np.concatenate(parts)
                assert value.shape == (len(chosen),512) and np.isfinite(value).all()
                embeddings[subset+'_'+modality+'_embeddings'] = value
    np.savez(args.output/'embeddings.npz', **embeddings)
    np.savez(args.output/'scalers.npz', image_scale=sx.scale_, image_min=sx.min_, text_scale=st.scale_, text_min=st.min_, semantic_scale=sa.scale_, semantic_min=sa.min_)
    record = dict(mode=args.mode, dataset=report['dataset'], fold=args.fold, seed=args.seed, epochs=epochs,
        steps=len(history), history=history, device=args.device, torch_version=torch.__version__,
        backend='pytorch', complete=args.mode=='train', checkpoint_reload_exact=True,
        split_sha256=sha(split_dir(ds)/f'fold_{args.fold}.npz'), checkpoint_sha256=sha(checkpoint),
        source_sha256={p.name:sha(p) for p in (Path(__file__),Path(__file__).with_name('torch_model.py'),Path(__file__).with_name('train.py'))},
        objective='JFSE section 3.4 equations 17-19; WGAN-GP/CMPM/GRL/shared beta,gamma,lambda',
        loss_order=['discriminator x5','generator','regressor','domain'],
        loss_weights=dict(beta_da=args.beta_da,gamma_adv=args.gamma_adv,lambda_cyc=args.lambda_cyc),
        unseen_columns=unseen_columns.tolist(), unseen_seed=args.seed+1,
        unseen_sampling='uniform semantic classes; no unseen real samples',
        method='JFSE continuous; PyTorch port',label_matching='exact complete-label-vector equality',
        preprocessing='MinMax fit on fold training samples only',
        migration='same objective/update order; framework RNG and Adam epsilon bias-correction placement differ from TF1')
    (args.output/'run.json').write_text(json.dumps(record,indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    for name in ('data','semantics'): p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--output',type=Path)
    p.add_argument('--fold',type=int,choices=(1,2,3,4),default=1)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--mode',choices=('check','smoke','train'),default='check')
    p.add_argument('--epochs',type=int,default=500)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--unseen-batch-size',type=int,default=0)
    p.add_argument('--beta-da',type=float,default=.0001)
    p.add_argument('--gamma-adv',type=float,default=.01)
    p.add_argument('--lambda-cyc',type=float,default=.1)
    p.add_argument('--seed',type=int,default=2026)
    a=p.parse_args()
    if a.epochs<=0 or a.batch_size<=0 or a.unseen_batch_size<0: p.error('invalid training budget')
    if not all(np.isfinite(v) and v>0 for v in (a.beta_da,a.gamma_adv,a.lambda_cyc)):p.error('loss weights must be positive and finite')
    if a.mode!='check' and a.output is None:p.error('--output required')
    run(a)
