"""待批准的一次受控短训；默认仅显示命令，绝不自动启动全量实验。"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--paths', type=Path, default=Path('configs/paths.server.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['cuda:0'], default='cuda:0')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    out = args.output.resolve()
    entry = read(args.paths)['datasets']['mirflickr']
    cfg = root/'configs/gzsl_alignment_repair_short.json'
    config = read(cfg)
    assert config['atanh_mode'] == 'inverse_square' and config['refinement_alignment_weight'] == 15.0
    assert all(config[k] == 1 for k in ('pretrain_epochs', 'alignment_epochs', 'joint_epochs'))
    common = [sys.executable, '-B', '-u', 'train_gzsl.py', '--dataset', 'mirflickr', '--fold', '1',
              '--base', entry['base'], '--splits', entry['splits'], '--text-features', entry['text_features'],
              '--image-root', entry['image_root'], '--backbone-weights', read(args.paths)['inception_weights'],
              '--config', str(cfg), '--device', args.device, '--seed', '2026', '--workers', '0']
    prefix = out/'shared/alignment.pt'
    commands = [
        ('shared', common+['--stop-after-alignment', '--output', str(out/'shared')]),
        ('formula_only', common+['--resume-alignment', str(prefix), '--refinement-alignment-weight', '0', '--output', str(out/'formula_only')]),
        ('aligned_hrn', common+['--resume-alignment', str(prefix), '--refinement-alignment-weight', '15', '--output', str(out/'aligned_hrn')])]
    plan = {'dataset': 'mirflickr', 'fold': 1, 'train_samples': 5000, 'query_used': False,
            'device': args.device, 'total_training_epochs': 4, 'full_suite_enabled': False,
            'commands': commands,
            'acceptance': ['same starting model, RNG and training order', 'finite completed training and unchanged frozen TTA',
                           'terminal dominant code fraction <= its start',
                           'terminal disjoint-label same-code rate <= its start and < formula-only control',
                           'terminal binary positive-negative gap > 0 and >= formula-only control'],
            'scope': 'One fixed short controlled experiment; no parameter search, no query evaluation, no full-suite launch.'}
    print(json.dumps(plan, indent=2, ensure_ascii=False), flush=True)
    if not args.execute:
        return
    out.mkdir(parents=True, exist_ok=False)
    manifest = {**plan, 'status': 'running', 'stages': [],
                'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
                'config_sha256': sha(cfg), 'source_sha256': {str(p.relative_to(root)): sha(p) for p in root.rglob('*.py') if 'runs' not in p.parts}}
    def save():
        (out/'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    prefix_sha = None
    for name, command in commands:
        log = out/(name+'.log')
        stage = {'name': name, 'command': command, 'start': datetime.now().isoformat(), 'log': str(log)}
        manifest['stages'].append(stage)
        save()
        with log.open('w') as f:
            p = subprocess.Popen(command, cwd=root, stdout=f, stderr=subprocess.STDOUT)
            stage['pid'] = p.pid
            save()
            print(json.dumps(stage), flush=True)
            stage['returncode'] = p.wait()
        stage['end'] = datetime.now().isoformat()
        if stage['returncode']:
            manifest['status'] = 'failed'
            save()
            raise SystemExit(stage['returncode'])
        if name == 'shared':
            prefix_sha = sha(prefix)
        assert sha(prefix) == prefix_sha
        save()
    initializations = [read(out/name/'initialization.json') for name in ('formula_only', 'aligned_hrn')]
    conditions = {key: initializations[0][key] == initializations[1][key] for key in ('base_sha256', 'backbone_sha256', 'source_sha256', 'rng_sha256')}
    logs = [json.loads((out/name/'train.jsonl').read_text().splitlines()[0]) for name in ('formula_only', 'aligned_hrn')]
    conditions['same_training_order'] = logs[0]['row_order_sha256'] == logs[1]['row_order_sha256']
    conditions['same_training_steps'] = logs[0]['steps'] == logs[1]['steps'] == 157
    conditions['frozen_tta_unchanged'] = all(read(out/name/'run.json')['frozen_tta_unchanged'] for name in ('formula_only', 'aligned_hrn'))
    start = read(out/'aligned_hrn/diagnostics_joint_start.json')['streams']['4']
    control = read(out/'formula_only/diagnostics_joint_epoch_1.json')['streams']['4']
    candidate = read(out/'aligned_hrn/diagnostics_joint_epoch_1.json')['streams']['4']
    checks = {
        'controlled_conditions': all(conditions.values()),
        'dominance_not_worse_than_start': candidate['dominant_code_fraction'] <= start['dominant_code_fraction'],
        'semantic_collision_not_worse_than_start': candidate['semantic_collision']['rate'] <= start['semantic_collision']['rate'],
        'semantic_collision_below_control': candidate['semantic_collision']['rate'] < control['semantic_collision']['rate'],
        'binary_gap_positive': candidate['binary_positive_minus_negative'] > 0,
        'binary_gap_at_least_control': candidate['binary_positive_minus_negative'] >= control['binary_positive_minus_negative']}
    summary = {'controlled_conditions': conditions, 'start': start, 'formula_only': control,
               'aligned_hrn': candidate, 'checks': checks, 'short_validation_passed': all(checks.values()),
               'formal_experiment_ready': False, 'query_used': False}
    (out/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    manifest.update(status='completed', short_validation_passed=summary['short_validation_passed'])
    save()
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
