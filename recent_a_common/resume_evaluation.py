"""仅从已保存的模型输出补齐评价，不构建模型或启动训练。"""
import argparse
import datetime
import json
import shutil
from pathlib import Path
import torch
from .data import Corpus, digest
from .evaluate import evaluate_all


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:1')
    args = parser.parse_args()
    out = args.output.resolve()
    config = json.loads((out / 'run.json').read_text())
    assert not config.get('smoke')
    assert (out / 'model_delta.pt').is_file()
    for name, expected_hash in config['provenance']['sha256'].items():
        assert digest(name) == expected_hash, 'Input changed: ' + name
    corpus = Corpus(config['dataset'], config['fold'])
    expected = ['32bit', '8bit', '16bit', '64bit', '128bit', 'continuous']
    missing = [kind for kind in expected if not (out / ('results_' + kind + '.json')).exists()]
    assert missing, 'No missing evaluation to resume'
    stamp = datetime.datetime.now().strftime('%Y%m%dT%H%M%S_%f')
    backup = out / ('evaluation_backup_' + stamp)
    backup.mkdir()
    shutil.copy2(out / 'run.json', backup / 'run.json')
    for kind in missing:
        for path in out.glob('*' + kind + '*.npz'):
            if path.name.startswith('per_query_'):
                shutil.copy2(path, backup / path.name)
    torch.set_num_threads(2)
    torch.cuda.set_device(args.device)
    print('RESUME', out, missing, args.device, flush=True)
    results = evaluate_all(out, corpus, args.device, kinds=missing)
    assert set(results) == set(expected)
    config.update(status='complete', checkpoint_sha256=digest(out / 'model_delta.pt'))
    config['evaluation_recovery'] = dict(completed_at=datetime.datetime.now().isoformat(),
        kinds=missing, device=args.device, training=False, source_sha256=digest(Path(__file__)))
    (out / 'run.json').write_text(json.dumps(config, indent=2))
    print('COMPLETE', out, flush=True)


if __name__ == '__main__':
    main()
