"""为 JFSE/ZSDH-ACC 提取 CLIP 类别名称语义；不使用样本来拟合。"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.io import savemat

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'methods/papers/MSIH/feature_prep'))

p = argparse.ArgumentParser()
p.add_argument('--splits', type = Path, required = True)
p.add_argument('--checkpoint', type = Path, required = True)
p.add_argument('--output', type = Path, required = True)
p.add_argument('--device', default = 'cuda:0')
a = p.parse_args()
# 仅在实际提取时加载CLIP依赖，帮助信息不要求安装全部模型环境。
from extract_msih_features import load_encoder, tokenize, sha256, WEIGHT_SHA
from vendor_clip.simple_tokenizer import SimpleTokenizer

assert sha256(a.checkpoint) == WEIGHT_SHA
classes = json.loads((a.splits / 'classes.json').read_text())
prompts = ['a photo of a ' + c['name'] + '.' for c in classes['columns']]
if a.device.startswith('cuda:'):
	torch.cuda.set_device(torch.device(a.device))
model = load_encoder(a.checkpoint, a.device)
tokens, truncated = tokenize(prompts, SimpleTokenizer())
assert not any(truncated)
with torch.no_grad():
	values = model.encode_text(tokens.to(a.device)).float().cpu().numpy()
assert values.shape == (len(prompts), 512) and np.isfinite(values).all()
a.output.mkdir(parents = True, exist_ok = False)
np.save(a.output / 'class_semantics.npy', values)
savemat(a.output / 'class_semantics.mat', { 'class_semantics': values })
(a.output / 'metadata.json').write_text(
	json.dumps(
		{
			'class_names': [c['name'] for c in classes['columns']],
			'prompts': prompts, 'weight_sha256': WEIGHT_SHA, 'classes_sha256': sha256(a.splits / 'classes.json'),
			'device': a.device, 'model': 'OpenAI CLIP ViT-B/16', 'normalization': 'none', 'dtype': 'float32',
			'source': 'class names only; no sample labels used for fitting',
			'sha256': sha256(a.output / 'class_semantics.npy')
		}, indent = 2
		)
	)
print(json.dumps({ 'classes': len(prompts), 'shape': list(values.shape), 'output': str(a.output) }))
