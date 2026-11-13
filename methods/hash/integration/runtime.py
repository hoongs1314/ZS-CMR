"""Author model/loss/optimizer wiring. One method per process (upstream import names collide)."""
import argparse
import importlib
import logging
import sys
from pathlib import Path
from types import SimpleNamespace
import torch

ROOT = Path(__file__).resolve().parents[1]

def activate(method):
    sys.path.insert(0, str(ROOT/method))
    if method == 'DPBE':
        sys.path.insert(0, str(ROOT/method/'train/DPBE/stochman'))

def author_args(method, dataset, bits):
    saved = sys.argv
    sys.argv = saved[:1]
    try:
        if method == 'IDGH':
            from utils.get_args import get_args
            args = get_args()
            args.batch_size = 64  # Author main.py overrides parser default 128.
        elif method in ('DPBE','DDSPH'):
            path = 'train.DPBE.get_args' if method == 'DPBE' else 'train.get_args'
            args = importlib.import_module(path).get_args(argparse.Namespace(method=method, dataset=dataset, output_dim=bits, is_train=True))
        else:
            from omegaconf import OmegaConf
            ds = {'coco2017':'coco','nuswide':'nuswide','mirflickr':'flickr'}[dataset]
            config_bits = bits if bits in (16,32,64) else 32
            cfg = OmegaConf.load(ROOT/method/f'configs/KDPH/config-{ds}-{config_bits}.yaml')
            args = argparse.Namespace(**dict(cfg.run))
            args.cfg = cfg
            args.config_source = f'configs/KDPH/config-{ds}-{config_bits}.yaml'
        args.output_dim = bits
        args.dataset = dataset
        args.is_train = True
        args.noise_rate = 0.0
        return args
    finally:
        sys.argv = saved

def build(method, args, loader, logger):
    if method in ('IDGH','DPBE','DDSPH'):
        module, name = {'IDGH':('train.hash_train','Trainer'), 'DPBE':('train.DPBE.hash_train','DPBETrainer'), 'DDSPH':('train.hash_train','DDSPHTrainer')}[method]
        cls = getattr(importlib.import_module(module), name)
        trainer = cls.__new__(cls)
        trainer.args, trainer.rank = args, torch.device(args.device)
        trainer.logger, trainer.writer = logger, object()
        trainer.train_loader = loader
        trainer.global_step = 0
        trainer._init_model()
        return trainer
    from models.KDPH.KDPH import KDPH
    from models.common.optimizer import BertAdam
    args.cfg.model.clip_path = args.clip_path
    args.cfg.model.numclass = args.nclass
    model = KDPH.from_config(args.cfg.model, args.output_dim, args.train_num).float().to(args.device)
    cfg = args.cfg.optimizer
    optimizer = BertAdam([{'params':model.backbone.parameters(), 'lr':cfg.clip_lr},
                          {'params':model.hash.parameters(), 'lr':cfg.lr}],
        lr=cfg.lr, warmup=cfg.warmup_proportion, schedule=cfg.schedule, b1=cfg.b1,
        b2=cfg.b2, e=cfg.e, t_total=len(loader)*args.epochs,
        weight_decay=cfg.weight_decay, max_grad_norm=cfg.max_grad_norm)
    proxy_optimizer = torch.optim.AdamW(model.hyp.parameters(), lr=cfg.hyp.lr, weight_decay=cfg.hyp.weight_decay)
    return SimpleNamespace(model=model, optimizer=optimizer, optimizer_loss=proxy_optimizer,
                           train_loader=loader, args=args)

def train_epoch(method, trainer, epoch):
    if method != 'KDPH':
        trainer.train_epoch(epoch)
        return
    trainer.model.train()
    for image, text, mask, label, index in trainer.train_loader:
        device = trainer.args.device
        image, text, label = image.to(device), text.to(device), label.to(device)
        ih, th = trainer.model(image, text, return_loss=False)
        loss, _ = trainer.model.object_function(ih, th, label, index.numpy())
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite KDPH loss')
        trainer.optimizer.zero_grad()
        trainer.optimizer_loss.zero_grad()
        loss.backward()
        trainer.optimizer.step()
        trainer.optimizer_loss.step()
        logging.info('epoch=%d loss=%.6f', epoch, loss.item())

def guard_updates(trainer):
    counters = {'optimizer_steps':0, 'finite_gradient_checks':0, 'zero_gradient_batches':0}
    def check(optimizer, args, kwargs):
        grads = [p.grad for group in optimizer.param_groups for p in group['params'] if p.grad is not None]
        if not all(torch.isfinite(g).all() for g in grads):
            raise FloatingPointError('Non-finite gradients; training stopped')
        if not grads:
            # IDGH intentionally skips backward when the mined triplet loss is zero.
            counters['zero_gradient_batches'] += 1
        counters['optimizer_steps'] += 1
        counters['finite_gradient_checks'] += len(grads)
    trainer.optimizer.register_step_pre_hook(check)
    if hasattr(trainer,'optimizer_loss'):
        trainer.optimizer_loss.register_step_pre_hook(check)
    return counters

def checkpoint(trainer, path, manifest):
    state = {'model':trainer.model.state_dict(), 'manifest':manifest}
    for name in ('criterion','estimator','optimizer','optimizer_loss'):
        value = getattr(trainer,name,None)
        if value is not None:
            state[name] = value.state_dict()
    torch.save(state,path)

@torch.no_grad()
def encode(method, trainer, dataset, modality, batch_size, workers):
    import numpy as np
    from torch.utils.data import DataLoader
    from .data import EvalDataset
    from torch.nn.utils import parameters_to_vector, vector_to_parameters
    trainer.model.eval()
    loader = DataLoader(EvalDataset(dataset, modality), batch_size=batch_size, num_workers=workers, shuffle=False)
    sums = np.zeros((len(dataset), trainer.args.output_dim), dtype=np.float64)
    counts = np.zeros(len(dataset), dtype=np.int64)
    for value, rows in loader:
        value = value.to(trainer.args.device)
        if method == 'DPBE':
            # Same posterior draws for query/gallery and all captions; restore MAP weights.
            head = trainer.model.image_hash if modality == 'image' else trainer.model.text_hash
            features = getattr(trainer.model.clip, 'encode_'+modality)(value)
            mean = parameters_to_vector(head.parameters()).detach().clone()
            draws = trainer.nn_weight_samples_i if modality == 'image' else trainer.nn_weight_samples_t
            values = []
            try:
                for draw in draws:
                    vector_to_parameters(draw,head.parameters())
                    values.append(torch.nn.functional.normalize(head(features),dim=-1))
                representation = torch.stack(values).mean(0)
            finally:
                vector_to_parameters(mean,head.parameters())
        else:
            representation = getattr(trainer.model,'encode_'+modality)(value)
        if not torch.isfinite(representation).all():
            raise FloatingPointError('Non-finite retrieval representations')
        np.add.at(sums,rows.numpy(),representation.cpu().numpy())
        np.add.at(counts,rows.numpy(),1)
    assert (counts > 0).all()
    sums /= counts[:,None]
    return np.where(sums >= 0,1,-1).astype(np.int8)
