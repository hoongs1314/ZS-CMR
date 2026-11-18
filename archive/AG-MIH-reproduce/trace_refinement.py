"""重放既有延迟初始化路径的前20次更新；不修改目标，不使用查询集。"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
from torch.utils.data import DataLoader

from agmih.backbone import InceptionV3Regions
from agmih.gzsl_attributes import fit_attributes, class_prototypes
from agmih.gzsl_data import PairDataset
from agmih.gzsl_losses import paired_joint_losses
from agmih.gzsl_protocol import load_protocol, load_base, load_text_features, digest
from agmih.gzsl_training import restore_rng, state_digest
from agmih.losses import training_statistics, pseudo_supervision
from agmih.model import AGMIH
from agmih.runtime import cuda_device, set_seed
from diagnose_refinement import text_diagnostics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--comparison', type=Path, required=True)
    parser.add_argument('--paths', type=Path, default=Path('configs/paths.server.json'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    device = cuda_device(args.device)
    set_seed(2026)
    paths = json.loads(args.paths.read_text())
    entry = paths['datasets']['mirflickr']
    prefix_path = args.comparison/'shared/alignment.pt'
    prefix_hash = digest(prefix_path)
    prefix = torch.load(prefix_path, map_location='cpu', weights_only=True)
    cfg = dict(prefix['config'])
    cfg.setdefault('atanh_mode', 'legacy_minus_one')  # 使用检查点对应的激活模式。
    bundle = load_protocol('mirflickr', entry['splits'], 1)
    assert prefix['signature']['split_sha256'] == bundle['sha256']
    samples, texts = load_base(entry['base'], bundle)
    features, positions, _ = load_text_features(entry['text_features'], bundle, samples)
    train, seen = bundle['split']['train'], bundle['split']['seen_columns']
    attrs, _ = fit_attributes(texts, train, cfg['max_attributes'], cfg['attribute_min_df'], cfg['attribute_max_df_ratio'])
    train_features = np.asarray(features[positions[train]])
    prototypes, category_text = class_prototypes(attrs, train_features, bundle['labels'][train][:, seen])
    assert np.array_equal(prototypes, prefix['class_attribute_prototypes'].numpy())
    cooccurrence, similarity = training_statistics(torch.as_tensor(attrs, device=device), torch.as_tensor(category_text, device=device))
    prototypes = torch.as_tensor(prototypes, device=device)
    backbone = InceptionV3Regions(weights_path=paths['inception_weights'])
    model = AGMIH(cfg, cooccurrence, backbone).to(device)
    model.load_state_dict(prefix['model'])
    model.initialize_refinements()
    tta_hash = state_digest(model.streams[4].tta.state_dict())
    init = json.loads((args.comparison/'delayed/initialization.json').read_text())
    assert state_digest(model.streams[0].state_dict()) == init['base_sha256']
    assert state_digest(backbone.state_dict()) == init['backbone_sha256']
    assert state_digest(model.streams[4].state_dict()) == init['source_sha256']
    dataset = PairDataset(train, samples, bundle['labels'], features, positions, entry['image_root'], attrs)
    loader = DataLoader(dataset, batch_size=cfg['batch_size'], shuffle=True, num_workers=0,
                        pin_memory=True, generator=torch.Generator().manual_seed(2026))
    restore_rng(prefix['rng'], loader.generator, device)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                                 lr=cfg['lr'], betas=(0.9, 0.99))
    initial = text_diagnostics(model.streams[4], train_features, device)
    assert initial['unique_codes'] == 1006 and initial['dominant_fraction'] == .1586
    result = {'status': 'running', 'device': str(device), 'max_steps': 20, 'optimizer_steps': 0,
              'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
              'source_sha256': prefix_hash, 'initial_state_matches_original': True,
              'loss_unchanged': True, 'query_used': False, 'initial_text': initial,
              'config': cfg, 'steps': []}
    model.train()
    order = hashlib.sha256()
    for step, (images, text, labels, target, rows) in enumerate(loader, 1):
        optimizer.zero_grad(set_to_none=True)
        instances = backbone(images.to(device))
        outputs = model(instances, text.to(device))
        losses = paired_joint_losses(model, outputs, instances, target.to(device), labels[:, seen].to(device), prototypes, similarity)
        total = sum(losses.values())
        assert torch.isfinite(total)
        total.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        ath_norm = sum(p.grad.square().sum() for p in model.streams[4].ath.parameters()).sqrt().item()
        optimizer.step()
        order.update(rows.numpy().astype('<i8').tobytes())
        record = {'step': step, 'training_rows': rows.tolist(),
                  'losses_before_update': {k: v.item() for k, v in losses.items()},
                  'last_ath_gradient_norm': ath_norm}
        if step in (1, 2, 5, 10, 20):
            record['text_after_update'] = text_diagnostics(model.streams[4], train_features, device)
            pseudo, _ = pseudo_supervision(outputs[3]['attributes'], instances, target.to(device), cfg['pseudo_threshold'])
            record['empty_pseudo_region_fraction_before_update'] = (pseudo.sum(-1) == 0).float().mean().item()
        result['steps'].append(record)
        result['optimizer_steps'] = step
        print(json.dumps(record, allow_nan=False), flush=True)
        if step == 20:
            break
    assert result['optimizer_steps'] == 20
    assert tta_hash == state_digest(model.streams[4].tta.state_dict())
    assert digest(prefix_path) == prefix_hash
    # 独立重建整个原轮次顺序，核对原157步记录，而非只比较20步内部摘要。
    verify_generator = torch.Generator()
    verify_generator.set_state(prefix['rng']['loader'])
    order_loader = DataLoader(torch.as_tensor(train), batch_size=cfg['batch_size'], shuffle=True,
                              generator=verify_generator, num_workers=0)
    full_order, first_order = hashlib.sha256(), hashlib.sha256()
    for index, rows in enumerate(order_loader):
        data = rows.numpy().astype('<i8').tobytes()
        full_order.update(data)
        if index < 20:
            first_order.update(data)
    original = json.loads((args.comparison/'delayed/train.jsonl').read_text().splitlines()[0])
    assert full_order.hexdigest() == original['row_order_sha256']
    assert first_order.hexdigest() == order.hexdigest()
    result.update(status='completed', frozen_tta_unchanged=True, original_checkpoint_unchanged=True,
                  row_order_matches_original=True, row_order_sha256=order.hexdigest())
    (args.output/'trace.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print('TRACE_COMPLETED', args.output, flush=True)


if __name__ == '__main__':
    main()
