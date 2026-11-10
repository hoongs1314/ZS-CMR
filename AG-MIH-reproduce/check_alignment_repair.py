"""GPU 零更新验收：公式、损失连接和固定训练批次的梯度标定。"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from agmih.backbone import InceptionV3Regions
from agmih.gzsl_attributes import fit_attributes, class_prototypes
from agmih.gzsl_data import PairDataset
from agmih.gzsl_losses import paired_joint_losses, paired_intermodal_loss
from agmih.gzsl_protocol import load_protocol, load_base, load_text_features, digest
from agmih.gzsl_training import state_digest
from agmih.losses import training_statistics
from agmih.model import AGMIH, ATH
from agmih.runtime import cuda_device, set_seed
from diagnose_refinement import gradient, cosine


def check_formula(device):
    ath = ATH(1, 1).to(device).double()
    ath.layers = nn.Identity()
    errors = []
    for mu in (0.5, 1.0, 2.0):
        with torch.no_grad():
            ath.raw_mu.fill_(math.log(math.expm1(mu)))
        x = torch.tensor([-0.3, 0.0, 0.4], device=device, dtype=torch.float64, requires_grad=True)
        y = ath(x)
        expected = torch.tensor([math.tanh(mu*v) + .01/mu**2 for v in (-.3, 0., .4)],
                                device=device, dtype=torch.float64)
        dx, dr = torch.autograd.grad(y.sum(), (x, ath.raw_mu))
        expected_dx = mu * (1 - torch.tanh(mu*x).square())
        expected_dr = sum(v*(1-math.tanh(mu*v)**2)-.02/mu**3 for v in (-.3, 0., .4)) * (1-math.exp(-mu))
        assert torch.allclose(y, expected, atol=1e-12, rtol=1e-12)
        assert torch.allclose(dx, expected_dx, atol=1e-12, rtol=1e-12)
        assert abs(dr.item()-expected_dr) < 1e-12
        errors.append({'mu': mu, 'forward_max_error': (y-expected).abs().max().item(),
                       'raw_mu_derivative_error': abs(dr.item()-expected_dr)})
    ath.atanh_mode = 'legacy_minus_one'
    assert torch.allclose(ath(x), torch.tanh(ath.mu*x)+.01*(ath.mu-1).square())
    return errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--paths', type=Path, default=Path('configs/paths.server.json'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    device = cuda_device(args.device)
    set_seed(2026)
    formula = check_formula(device)
    checkpoint_sha = digest(args.checkpoint)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    cfg = dict(checkpoint['config'])
    # 旧参数仅作静态检查起点；明确覆盖计算模式，不冒充修正公式训练出的模型。
    cfg.update(atanh_mode='inverse_square', refinement_alignment_weight=1.0)
    paths = json.loads(args.paths.read_text())
    entry = paths['datasets']['mirflickr']
    bundle = load_protocol('mirflickr', entry['splits'], 1)
    assert checkpoint['signature']['split_sha256'] == bundle['sha256']
    samples, texts = load_base(entry['base'], bundle)
    features, positions, _ = load_text_features(entry['text_features'], bundle, samples)
    train, seen = bundle['split']['train'], bundle['split']['seen_columns']
    attrs, metadata = fit_attributes(texts, train, cfg['max_attributes'], cfg['attribute_min_df'], cfg['attribute_max_df_ratio'])
    prototypes, category_text = class_prototypes(attrs, np.asarray(features[positions[train]]), bundle['labels'][train][:, seen])
    assert np.array_equal(prototypes, checkpoint['class_attribute_prototypes'].numpy())
    cooccurrence, similarity = training_statistics(torch.as_tensor(attrs, device=device), torch.as_tensor(category_text, device=device))
    prototypes = torch.as_tensor(prototypes, device=device)
    backbone = InceptionV3Regions(weights_path=paths['inception_weights'])
    model = AGMIH(cfg, cooccurrence, backbone).to(device).eval()
    model.load_state_dict(checkpoint['model'])
    model.initialize_refinements()
    del checkpoint
    model_before = state_digest(model.state_dict())
    dataset = PairDataset(train[:64], samples, bundle['labels'], features, positions, entry['image_root'], attrs[:64])
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    report = {'status': 'running', 'optimizer_steps': 0, 'query_used': False,
              'device': str(device), 'gpu': torch.cuda.get_device_name(device),
              'formula_checks': formula, 'source_checkpoint_sha256': checkpoint_sha,
              'source_is_legacy_training': True, 'forward_mode': 'inverse_square',
              'mode': 'eval_fixed_batchnorm_detached_backbone',
              'split_sha256': bundle['sha256'], 'training_rows': train[:64].tolist(),
              'zero_attribute_samples': metadata['zero_attribute_training_samples'], 'batches': []}
    vectors = []
    for images, text, labels, target, rows in loader:
        with torch.no_grad():
            instances = backbone(images.to(device))
        outputs = model(instances, text.to(device))
        labels, target = labels[:, seen].to(device), target.to(device)
        model.cfg['refinement_alignment_weight'] = 0.0
        old = paired_joint_losses(model, outputs, instances, target, labels, prototypes, similarity)
        old_grads = torch.autograd.grad(sum(old.values()), tuple(o['text_hash'] for o in outputs),
                                       retain_graph=True, allow_unused=True)
        assert old_grads[0] is not None and all(g is None for g in old_grads[1:])
        model.cfg['refinement_alignment_weight'] = 1.0
        new = paired_joint_losses(model, outputs, instances, target, labels, prototypes, similarity)
        new_grads = torch.autograd.grad(sum(new.values()), tuple(o['text_hash'] for o in outputs),
                                       retain_graph=True, allow_unused=True)
        assert all(g is not None and torch.isfinite(g).all() and g.norm() > 0 for g in new_grads)
        assert all(torch.equal(old[k], new[k]) for k in old)
        batch = {'rows': rows.tolist(), 'text_output_gradient_norms': [g.norm().item() for g in new_grads], 'streams': []}
        for u in range(1, len(outputs)):
            params = tuple(model.streams[u].ath.parameters())
            g_de = gradient(new[f'de_{u}'], params)
            g_align = gradient(new[f'inter_{u}'], params)
            total = gradient(sum(new.values()), params)
            assert torch.allclose(total, g_de+g_align, atol=2e-4, rtol=2e-4)
            assert g_align.norm() > 0
            item = {'stream': u, 'de_gradient_norm': g_de.norm().item(),
                    'alignment_gradient_norm': g_align.norm().item(),
                    'de_to_alignment_ratio': (g_de.norm()/g_align.norm()).item(),
                    'gradient_cosine': cosine(g_de, g_align),
                    'gradient_decomposition_max_error': (total-g_de-g_align).abs().max().item()}
            batch['streams'].append(item)
            vectors.append((g_de.detach(), g_align.detach(), item))
        report['batches'].append(batch)
        print(json.dumps(batch, allow_nan=False), flush=True)
        del outputs, old, new, total, instances, old_grads, new_grads
    # 一次性规则：取固定两批、四流的最大梯度范数比向上取整，不搜索查询指标。
    weight = max(1, math.ceil(max(item['de_to_alignment_ratio'] for _, _, item in vectors)))
    first_adam_ok = True
    for gd, ga, item in vectors:
        combined = gd + weight*ga
        delta = -cfg['lr']*combined/(combined.abs()+1e-8)
        item['weighted_gradient_cosine_to_alignment'] = cosine(combined, ga)
        item['first_adam_alignment_directional_change'] = (ga*delta).sum().item()
        first_adam_ok &= item['first_adam_alignment_directional_change'] < 0
    assert state_digest(model.state_dict()) == model_before
    assert digest(args.checkpoint) == checkpoint_sha
    report.update(status='completed', model_state_unchanged=True, checkpoint_unchanged=True,
                  formula_passed=True, all_hrn_text_paths_connected=True,
                  original_loss_terms_unchanged=True, recommended_alignment_weight=weight,
                  calibration_rule='ceil(max(de_ath_grad_norm / alignment_ath_grad_norm)), fixed 64 training samples',
                  first_adam_alignment_descent_all_batches=bool(first_adam_ok),
                  limitation='Only local first-order evidence; no optimizer update, no training outcome verified.')
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print('REPAIR_CHECK_COMPLETED', weight, first_adam_ok, flush=True)


if __name__ == '__main__':
    main()
