"""固定训练样本上的只读梯度诊断；无优化器、无查询集、无模型写回。"""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from agmih.backbone import InceptionV3Regions
from agmih.gzsl_attributes import fit_attributes, class_prototypes
from agmih.gzsl_data import PairDataset
from agmih.gzsl_losses import paired_joint_losses, paired_intermodal_loss
from agmih.gzsl_protocol import load_protocol, load_base, load_text_features, digest
from agmih.gzsl_training import state_digest
from agmih.losses import pseudo_supervision, training_statistics
from agmih.model import AGMIH
from agmih.runtime import cuda_device, set_seed


def stats(value):
    value = value.detach().float()
    assert torch.isfinite(value).all()
    return dict(mean=value.mean().item(), std=value.std(unbiased=False).item(),
                min=value.min().item(), max=value.max().item())


def gradient(loss, parameters):
    values = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).flatten()
                      for p, g in zip(parameters, values)])


def cosine(a, b):
    denom = a.norm() * b.norm()
    return None if denom.item() == 0 else (a @ b / denom).item()


@torch.no_grad()
def text_diagnostics(stream, features, device):
    hashes, attrs = [], []
    for start in range(0, len(features), 256):
        attributes = stream.tta(torch.as_tensor(features[start:start+256], device=device))
        hashes.append(stream.ath(attributes))
        attrs.append(attributes)
    hashes, attrs = torch.cat(hashes), torch.cat(attrs)
    codes = (hashes >= 0).to(torch.int8)
    _, counts = torch.unique(codes, dim=0, return_counts=True)
    return {'attributes': stats(attrs), 'hashes': stats(hashes),
            'attribute_sample_std_mean': attrs.std(0, unbiased=False).mean().item(),
            'hash_sample_std_mean': hashes.std(0, unbiased=False).mean().item(),
            'unique_codes': len(counts), 'dominant_fraction': counts.max().item()/len(codes),
            'constant_bits': (codes.max(0).values == codes.min(0).values).sum().item(),
            'mu': stream.ath.mu.item(),
            'activation_offset': stream.ath.activation_offset.item()}


def inspect_batch(model, batch, seen, prototypes, similarity, device):
    images, text, labels, target, rows = batch
    text, target, labels = text.to(device), target.to(device), labels[:, seen].to(device)
    # eval 模式固定 BatchNorm；本诊断只归因哈希/属性头，不模拟骨干更新轨迹。
    with torch.no_grad():
        instances = model.backbone(images.to(device))
    outputs = model(instances, text)
    losses = paired_joint_losses(model, outputs, instances, target, labels, prototypes, similarity)
    loss_to_text = torch.autograd.grad(sum(losses.values()), tuple(o['text_hash'] for o in outputs),
                                     retain_graph=True, allow_unused=True)
    output, previous = outputs[4], outputs[3]
    pseudo, _ = pseudo_supervision(previous['attributes'], instances, target, model.cfg['pseudo_threshold'])
    compatibility = pseudo @ prototypes.T
    category = compatibility.argmax(-1)
    empty = pseudo.sum(-1) == 0
    ties = (compatibility == compatibility.max(-1, keepdim=True).values).sum(-1) > 1
    same = category[:, :, None] == category[:, None, :]
    attrs = F.normalize(output['attributes'], dim=-1)
    cos = attrs @ attrs.transpose(1, 2)
    modified = cos - same.to(cos.dtype)
    h = output['image_hash']
    corr = .5 * (h @ h.transpose(1, 2))
    element = (corr * modified).sigmoid()
    same_loss = (element * same).sum((1, 2)).mean()
    different_loss = (element * ~same).sum((1, 2)).mean()
    assert torch.allclose(same_loss + different_loss, losses['de_4'])
    ath = tuple(model.streams[4].ath.parameters())
    car = tuple(model.streams[4].car.parameters())
    de_gradient = gradient(losses['de_4'], ath)
    same_gradient = gradient(same_loss, ath)
    different_gradient = gradient(different_loss, ath)
    valid_pair = (~empty)[:, :, None] & (~empty)[:, None, :]
    valid_loss = (element * valid_pair).sum((1, 2)).mean()
    unsupported_loss = (element * ~valid_pair).sum((1, 2)).mean()
    valid_gradient = gradient(valid_loss, ath)
    unsupported_gradient = gradient(unsupported_loss, ath)
    assert torch.allclose(valid_gradient + unsupported_gradient, de_gradient, rtol=1e-4, atol=1e-4)
    # 只作为已有公式的测量探针，绝不加到训练目标或执行参数更新。
    probe = paired_intermodal_loss(h, output['text_hash'], labels)
    probe_gradient = gradient(probe, ath)
    att_car, de_car = gradient(losses['att_4'], car), gradient(losses['de_4'], car)
    valid_car = gradient(valid_loss, car)
    unsupported_car = gradient(unsupported_loss, car)
    h_gradient = torch.autograd.grad(losses['de_4'], h, retain_graph=True)[0]
    image_codes = (h.detach() >= 0).to(torch.int8).flatten(0, 1)
    _, counts = torch.unique(image_codes, dim=0, return_counts=True)
    return {'rows': rows.tolist(), 'zero_attribute_images': (target.sum(-1) == 0).sum().item(),
            'losses': {k: v.item() for k, v in losses.items()},
            'total_gradient_to_text_hash': [None if g is None else g.norm().item() for g in loss_to_text],
            'input_scales': {'base_weighted_image': stats(outputs[0]['attributes'] * outputs[0]['attributes'].softmax(1)),
                             'refinement_image': stats(output['attributes']),
                             'refinement_text': stats(output['text_attributes'])},
            'pseudo': {'empty_fraction': empty.float().mean().item(),
                       'tied_max_fraction': ties.float().mean().item(),
                       'class_counts': torch.bincount(category.flatten(), minlength=len(prototypes)).tolist(),
                       'nonempty_class_counts': torch.bincount(category[~empty], minlength=len(prototypes)).tolist(),
                       'images_single_pseudo_class': (category.max(1).values == category.min(1).values).sum().item(),
                       'same_class_pair_fraction': same.float().mean().item()},
            'decorrelation': {'attribute_cosine': stats(cos), 'modified_cosine': stats(modified),
                              'pair_evidence_decomposition': {
                                  'valid_pair_fraction': valid_pair.float().mean().item(),
                                  'valid_loss': valid_loss.item(), 'unsupported_loss': unsupported_loss.item(),
                                  'valid_ath_gradient_norm': valid_gradient.norm().item(),
                                  'unsupported_ath_gradient_norm': unsupported_gradient.norm().item(),
                                  'valid_vs_unsupported_ath_cosine': cosine(valid_gradient, unsupported_gradient),
                                  'valid_vs_alignment_ath_cosine': cosine(valid_gradient, probe_gradient),
                                  'unsupported_vs_alignment_ath_cosine': cosine(unsupported_gradient, probe_gradient),
                                  'valid_car_gradient_norm': valid_car.norm().item(),
                                  'unsupported_car_gradient_norm': unsupported_car.norm().item(),
                                  'valid_car_vs_att_cosine': cosine(valid_car, att_car),
                                  'unsupported_car_vs_att_cosine': cosine(unsupported_car, att_car)},
                              'same_pair_loss': same_loss.item(), 'different_pair_loss': different_loss.item(),
                              'ath_gradient_norm': de_gradient.norm().item(),
                              'same_pair_ath_gradient_norm': same_gradient.norm().item(),
                              'different_pair_ath_gradient_norm': different_gradient.norm().item(),
                              'same_vs_different_gradient_cosine': cosine(same_gradient, different_gradient),
                              'de_vs_alignment_probe_gradient_cosine': cosine(de_gradient, probe_gradient),
                              'alignment_probe_gradient_norm': probe_gradient.norm().item(),
                              'car_att_gradient_norm': att_car.norm().item(),
                              'car_de_gradient_norm': de_car.norm().item(),
                              'car_att_vs_de_gradient_cosine': cosine(att_car, de_car),
                              'h_dot_gradient': (h.detach()*h_gradient).sum().item()},
            'image_hash': {'continuous': stats(h), 'unique_region_codes': len(counts),
                           'dominant_region_code_fraction': counts.max().item()/len(image_codes)},
            'alignment_probe_loss_not_optimized': probe.item()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--comparison', type=Path, required=True)
    parser.add_argument('--paths', type=Path, default=Path('configs/paths.server.json'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    device = cuda_device(args.device)
    set_seed(2026)
    # 固定前64条训练样本，不按诊断结果挑样本。
    paths = json.loads(args.paths.read_text())
    print(json.dumps({'status': 'started', 'device': str(device), 'optimizer_steps': 0}), flush=True)
    prefix = torch.load(args.comparison/'shared/alignment.pt', map_location='cpu', weights_only=True)
    bundle = load_protocol('mirflickr', paths['datasets']['mirflickr']['splits'], 1)
    entry = paths['datasets']['mirflickr']
    samples, texts = load_base(entry['base'], bundle)
    features, positions, _ = load_text_features(entry['text_features'], bundle, samples)
    train, seen = bundle['split']['train'], bundle['split']['seen_columns']
    cfg = dict(prefix['config'])
    cfg.setdefault('atanh_mode', 'legacy_minus_one')  # 使用检查点对应的激活模式。
    attrs, metadata = fit_attributes(texts, train, cfg['max_attributes'], cfg['attribute_min_df'], cfg['attribute_max_df_ratio'])
    train_features = np.asarray(features[positions[train]])
    prototypes, category_text = class_prototypes(attrs, train_features, bundle['labels'][train][:, seen])
    cooccurrence, similarity = training_statistics(torch.as_tensor(attrs, device=device), torch.as_tensor(category_text, device=device))
    assert np.array_equal(prototypes, prefix['class_attribute_prototypes'].numpy())
    prototypes = torch.as_tensor(prototypes, device=device)
    dataset = PairDataset(train[:64], samples, bundle['labels'], features, positions, entry['image_root'], attrs[:64])
    batches = list(DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0))
    backbone = InceptionV3Regions(weights_path=paths['inception_weights'])
    model = AGMIH(cfg, cooccurrence, backbone).to(device).eval()
    report = {'purpose': 'diagnosis_without_optimization', 'mode': 'eval_fixed_batchnorm_detached_visual_features',
              'device': str(device), 'gpu': torch.cuda.get_device_name(device), 'optimizer_steps': 0,
              'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
              'split_sha256': bundle['sha256'], 'training_rows': train[:64].tolist(),
              'zero_attribute_training_samples': metadata['zero_attribute_training_samples'], 'stages': {}}
    for stage in ('early_start', 'aligned_start', 'control_end', 'delayed_end'):
        if stage.endswith('start'):
            model.load_state_dict(prefix['model'])
            model.initialize_refinements(prefix['attribute_stream_state'] if stage == 'early_start' else None)
            checkpoint_path = args.comparison/'shared/alignment.pt'
        else:
            folder = 'control_trace' if stage == 'control_end' else 'delayed'
            checkpoint_path = args.comparison/folder/'last.pt'
            checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
            model.load_state_dict(checkpoint['model'])
            del checkpoint
        for stream in model.streams[1:]:
            stream.tta.requires_grad_(False)
        before = state_digest(model.state_dict())
        result = {'source_sha256': digest(checkpoint_path),
                  'text': text_diagnostics(model.streams[4], train_features, device),
                  'batches': [inspect_batch(model, batch, seen, prototypes, similarity, device) for batch in batches]}
        assert before == state_digest(model.state_dict())
        result['model_state_unchanged'] = True
        report['stages'][stage] = result
        print(json.dumps({'stage': stage, 'text': result['text'], 'model_state_unchanged': True}), flush=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print('DIAGNOSIS_COMPLETED', args.output, flush=True)


if __name__ == '__main__':
    main()
