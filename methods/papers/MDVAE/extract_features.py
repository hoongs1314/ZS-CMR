"""为 MDVAE 提取冻结 OpenAI CLIP 图文全局特征；只读取固定划分和本地权重。"""
import argparse
import json
import sys
from pathlib import Path

ROOT = next(
	p for p in Path(__file__).resolve().parents
	if (p / '零样本跨模态检索固定实验指导方案.md').is_file()
	)
sys.path.insert(0, str(ROOT))
from tools.runtime.config import dataset_paths

# 来源：https://github.com/openai/CLIP/blob/main/clip/clip.py
MODELS = {
	'ViT-B/16': ('5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f', 512),
	'ViT-L/14': ('b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836', 768),
}


def run(args):
	import numpy as np
	import torch
	from tools.data_access.fixed_splits import validate_splits
	feature_prep = ROOT / 'methods/papers/_shared'
	from methods.papers._shared.clip_inputs import prepare_inputs, preprocess_image, tokenize, sha256
	from methods.papers._shared.vendor_clip.model import build_model
	from methods.papers._shared.vendor_clip.simple_tokenizer import SimpleTokenizer

	if args.batch_size < 1 or args.limit < 0:
		raise ValueError('batch-size 必须为正，limit 不能为负')
	paths = dataset_paths(args.dataset)
	expected_sha, dim = MODELS[args.model]
	if sha256(args.checkpoint) != expected_sha:
		raise ValueError('权重与所选 OpenAI CLIP 型号不匹配')
	validate_splits(paths['splits'], args.dataset)
	meta, labels, eligible, samples, texts, source_hashes = prepare_inputs(paths['base'], paths['splits'])
	rows = eligible[:args.limit] if args.limit else eligible
	image_root = paths['images']
	device = torch.device(args.device)
	if device.type == 'cuda':
		torch.cuda.set_device(device)
		torch.backends.cuda.matmul.allow_tf32 = False
		torch.backends.cudnn.allow_tf32 = False
	state = torch.jit.load(str(args.checkpoint), map_location = 'cpu').state_dict()
	model = build_model(state).float().eval().to(device)
	model.requires_grad_(False)
	del state
	if model.text_projection.shape[1] != dim:
		raise ValueError('权重输出维度不符合所选型号')
	tokenizer = SimpleTokenizer()
	output = args.output.expanduser().resolve()
	output.mkdir(parents = True, exist_ok = False)
	info = dict(
		model = 'OpenAI CLIP ' + args.model, input_dims = [dim, dim], frozen = True,
		checkpoint_sha256 = expected_sha, normalization = 'none', precision = 'float32',
		image_preprocess = 'BICUBIC short-side resize, center crop, RGB, CLIP normalization; no EXIF rotation',
		image_size = int(model.visual.input_resolution), text_context = int(model.context_length),
		text_kind = meta['dataset'], multiple_texts = 'arithmetic mean of raw independently encoded captions',
		torch_version = torch.__version__, device = str(device)
		)
	split_hashes = { p.name: sha256(p) for p in paths['splits'].iterdir()
									 if p.name in ('classes.json', 'labels_task.npy', 'fold_1.npz', 'fold_2.npz', 'fold_3.npz','fold_4.npz') }
	report = dict(
		status = 'running', dataset = args.dataset, samples = len(rows), eligible = len(eligible),
		feature_info = info, base_sha256 = source_hashes, split_sha256 = split_hashes,
		extractor_sha256 = sha256(__file__), guide_sha256 = sha256(ROOT / '零样本跨模态检索固定实验指导方案.md'),
		source_sha256 = { str(p.relative_to(ROOT)): sha256(p) for p in
											[
												feature_prep / 'clip_inputs.py', *sorted((feature_prep / 'vendor_clip').glob('*.py')),
												feature_prep / 'vendor_clip/bpe_simple_vocab_16e6.txt.gz'
											] }
		)

	def save_report():
		(output / 'report.json').write_text(json.dumps(report, ensure_ascii = False, indent = 2), encoding = 'utf-8')

	save_report()
	image = np.lib.format.open_memmap(output / 'image.npy', mode = 'w+', dtype = 'float32', shape = (len(rows), dim))
	text = np.lib.format.open_memmap(output / 'text.npy', mode = 'w+', dtype = 'float32', shape = (len(rows), dim))
	np.save(output / 'row_indices.npy', rows)
	np.save(output / 'labels.npy', labels[rows])
	truncated_count = 0
	with torch.inference_mode(), (output / 'samples.jsonl').open('w', encoding = 'utf-8') as manifest:
		for start in range(0, len(rows), args.batch_size):
			batch = [int(r) for r in rows[start:start + args.batch_size]]
			images = torch.stack(
				[preprocess_image(
					image_root / samples[r]['image_path'],
					size = model.visual.input_resolution
					) for r in batch]
				).to(device)
			vi = model.encode_image(images).float().cpu().numpy()
			groups = [texts[samples[r]['sample_id']] for r in batch]
			flat = [t for group in groups for t in group]
			chunks, flags = [], []
			for offset in range(0, len(flat), args.batch_size):
				tokens, clipped = tokenize(
					[t['text'] for t in flat[offset:offset + args.batch_size]],
					tokenizer, model.context_length
					)
				chunks.append(model.encode_text(tokens.to(device)).float().cpu().numpy())
				flags.extend(clipped)
			vt = np.concatenate(chunks)
			if not np.isfinite(vi).all() or not np.isfinite(vt).all():
				raise ValueError('特征包含非有限值')
			image[start:start + len(batch)] = vi
			offset = 0
			for i, (row, group) in enumerate(zip(batch, groups)):
				text[start + i] = vt[offset:offset + len(group)].mean(axis = 0)
				truncated = [t['text_id'] for t, f in zip(group, flags[offset:offset + len(group)]) if f]
				truncated_count += len(truncated)
				manifest.write(
					json.dumps(
						dict(
							offset = start + i, row_index = row, sample_id = samples[row]['sample_id'],
							truncated_text_ids = truncated
							), ensure_ascii = False
						) + '\n'
					)
				offset += len(group)
			print(f'{start + len(batch)}/{len(rows)}', flush = True)
	image.flush();
	text.flush()
	del image, text
	report.update(
		status = 'complete' if len(rows) == len(eligible) else 'partial',
		truncated_text_records = truncated_count,
		output_sha256 = { name: sha256(output / name) for name in
											('image.npy', 'text.npy', 'labels.npy', 'row_indices.npy', 'samples.jsonl') }
		)
	save_report()


if __name__ == '__main__':
	p = argparse.ArgumentParser(description = __doc__)
	p.add_argument('--dataset', required = True, choices = ['mirflickr', 'nuswide', 'coco2017'])
	p.add_argument('--model', choices = MODELS, default = 'ViT-L/14')
	p.add_argument('--checkpoint', type = Path, required = True, help = '本地官方权重，不自动下载')
	p.add_argument('--output', type = Path, required = True, help = '必须使用尚不存在的独立目录')
	p.add_argument('--device', default = 'cuda:1')
	p.add_argument('--batch-size', type = int, default = 16)
	p.add_argument('--limit', type = int, default = 0, help = '只提取前 N 个固定样本用于检查；0 为全量')
	run(p.parse_args())
