"""从基础数据与 GZSL 划分提取 MSIH 所需的冻结 CLIP 特征。"""
import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from methods.papers._shared.vendor_clip.model import build_model
from methods.papers._shared.vendor_clip.simple_tokenizer import SimpleTokenizer

VERSION = "1.0.0"
from methods.papers._shared.clip_inputs import WEIGHT_SHA, load_encoder
WEIGHT_URL = f"https://openaipublic.azureedge.net/clip/models/{WEIGHT_SHA}/ViT-B-16.pt"
from methods.papers._shared.clip_inputs import (TEXT_KINDS, sha256, read_json, write_json, json_lines, require, prepare_inputs, preprocess_image, tokenize)


def head_contributions(attn, x, query_positions):
	"""计算指定 CLS/EOT query 的逐头输出；对所有 key 的贡献求和。
	x: sequence,batch,width；返回 batch,heads,width，包含均分的 out_proj bias。
	不改变原 CLIP 的 attention 计算。
	"""
	width, heads = attn.embed_dim, attn.num_heads
	batch, length = x.shape[1], x.shape[0]
	dh = width // heads
	q, k, v = F.linear(x, attn.in_proj_weight, attn.in_proj_bias).chunk(3, dim = -1)
	q = q.permute(1, 0, 2).reshape(batch, length, heads, dh)
	k = k.permute(1, 0, 2).reshape(batch, length, heads, dh)
	v = v.permute(1, 0, 2).reshape(batch, length, heads, dh)
	q = q[torch.arange(batch, device = x.device), query_positions]
	logits = torch.einsum("bhd,bshd->bhs", q, k) * (dh ** -0.5)
	# 图像 CLS query 可看所有 token；文本 EOT query 仅能看 EOT 及其之前。
	if getattr(attn, "_feature_causal", False):
		forbidden = torch.arange(length, device = x.device)[None, :] > query_positions[:, None]
		logits = logits.masked_fill(forbidden[:, None, :], float("-inf"))
	weights = logits.softmax(dim = -1)
	values = torch.einsum("bhs,bshd->bhd", weights, v)
	out = torch.einsum("bhd,ohd->bho", values, attn.out_proj.weight.reshape(width, heads, dh))
	if attn.out_proj.bias is not None:
		out = out + attn.out_proj.bias[None, None, :] / heads
	return out


def project_heads(parts, residual, ln, projection, global_features, sequence_lengths):
	"""TextSpan 式残差投影，随后按论文式(2)对 key token 取均值。
	最终 LN 的均值及偏置分配给 2*layers+1 个残差项，再均分给各头。
	使用原 CLIP 最终残差的标准差；每个头不独立调用 LayerNorm。
	"""
	parts = torch.stack(parts, dim = 1)  # B,L,H,width
	layers, heads = parts.shape[1:3]
	divisor = (2 * layers + 1) * heads
	mean = residual.mean(dim = -1, keepdim = True)
	std = (residual.var(dim = -1, unbiased = False, keepdim = True) + ln.eps).sqrt()
	z = parts - mean[:, None, None, :] / divisor
	z = z * ln.weight / std[:, None, None, :] + ln.bias / divisor
	z = z @ projection
	z = z / global_features.norm(dim = -1)[:, None, None, None].clamp_min(1e-12)
	z = z / sequence_lengths[:, None, None, None]
	return z.flatten(1, 2)


class HeadExtractor:
	def __init__(self, model):
		self.model = model
		self.parts = { "image": [], "text": [] }
		self.residual = { }
		self.positions = { }
		self.handles = []
		for modality, blocks, ln in [
			("image", model.visual.transformer.resblocks, model.visual.ln_post),
			("text", model.transformer.resblocks, model.ln_final),
		]:
			for block in blocks:
				block.attn._feature_causal = modality == "text"
				self.handles.append(block.attn.register_forward_pre_hook(self._attention_hook(modality)))
			self.handles.append(ln.register_forward_pre_hook(self._ln_hook(modality)))

	def _attention_hook(self, modality):
		def hook(module, args):
			self.parts[modality].append(head_contributions(module, args[0], self.positions[modality]))

		return hook

	def _ln_hook(self, modality):
		def hook(module, args):
			x = args[0]
			if modality == "text":
				x = x[torch.arange(x.shape[0], device = x.device), self.positions[modality]]
			self.residual[modality] = x

		return hook

	@torch.inference_mode()
	def images(self, images):
		self.parts["image"] = []
		self.positions["image"] = torch.zeros(len(images), dtype = torch.long, device = images.device)
		features = self.model.encode_image(images).float()
		count = self.model.visual.positional_embedding.shape[0]
		lengths = features.new_full((len(images),), count)
		heads = project_heads(
			self.parts["image"], self.residual["image"],
			self.model.visual.ln_post, self.model.visual.proj, features, lengths
			)
		return heads.float(), features

	@torch.inference_mode()
	def texts(self, tokens):
		self.parts["text"] = []
		self.positions["text"] = tokens.argmax(dim = -1)
		features = self.model.encode_text(tokens).float()
		lengths = (self.positions["text"] + 1).to(features.dtype)
		heads = project_heads(
			self.parts["text"], self.residual["text"],
			self.model.ln_final, self.model.text_projection, features, lengths
			)
		return heads.float(), features

	def close(self):
		for handle in self.handles:
			handle.remove()


def get_checkpoint(path):
	if not path.exists():
		path.parent.mkdir(parents = True, exist_ok = True)
		temporary = path.with_suffix(".download")
		print("下载 OpenAI ViT-B/16 权重（约 335 MB）……", flush = True)
		urllib.request.urlretrieve(WEIGHT_URL, temporary)
		require(sha256(temporary) == WEIGHT_SHA, "下载权重校验失败")
		temporary.replace(path)
	require(sha256(path) == WEIGHT_SHA, "权重不是指定的官方 ViT-B/16，SHA256 不符")
	return path


def check_record(data, sample, label):
	shapes = {
		"image_attn": (1, 144, 512), "text_attn": (1, 96, 512),
		"image_feat": (1, 512), "text_feat": (1, 512), "label": (1, len(label))
	}
	for key, shape in shapes.items():
		require(
			data[key].shape == shape and data[key].dtype == np.float32,
			f"{sample['sample_id']} 的 {key} 格式错误"
			)
		require(np.isfinite(data[key]).all(), f"{sample['sample_id']} 存在非有限数值")
	require(
		data["row_index"] == sample["row_index"] and data["sample_id"] == sample["sample_id"],
		"特征样本编号不匹配"
		)
	require(np.array_equal(data["label"][0], label), "特征标签不匹配")


def run(args):
	base, splits, output = args.input.resolve(), args.splits.resolve(), args.output.resolve()
	require(args.batch_size > 0 and args.limit >= 0, "batch-size 必须为正，limit 不能为负")
	from tools.data_access.fixed_splits import validate_splits
	from tools.runtime.config import folds_for
	validate_splits(splits, splits.name)
	fold_files = tuple(f"fold_{n}.npz" for n in folds_for(splits.name))
	meta, labels, eligible, samples, texts, source_hashes = prepare_inputs(base, splits)
	image_root = (args.image_root or Path(meta["image_root"])).resolve()
	rows = eligible if args.limit == 0 else eligible[:args.limit]
	for row in rows:
		path = image_root / samples[int(row)]["image_path"]
		require(path.is_file(), f"图片不存在: {path}")
	device = torch.device(args.device)
	if device.type == "cuda":
		require(torch.cuda.is_available(), "CUDA 不可用；本地测试可传 --device cpu")
		torch.cuda.set_device(device)
		torch.backends.cuda.matmul.allow_tf32 = False
		torch.backends.cudnn.allow_tf32 = False
	checkpoint = get_checkpoint(args.checkpoint.resolve())
	vendor = Path(__file__).resolve().parents[2] / "_shared/vendor_clip"
	signature = {
		"version": VERSION, "dataset": meta["dataset"], "weight_sha256": WEIGHT_SHA,
		"base_sha256": source_hashes,
		"split_sha256": { p.name: sha256(p) for p in sorted(splits.iterdir())
											if p.name in [
												"labels_task.npy", "classes.json", "protocol.json",
												*fold_files
											] },
		"extractor_sha256": sha256(__file__), "clip_inputs_sha256": sha256(vendor.parent / "clip_inputs.py"),
		"vendor_sha256": { p.name: sha256(p) for p in vendor.iterdir()
											 if p.suffix in (".py", ".gz") },
		"image_root": str(image_root), "image_source_hashes": False,
		"precision": "float32", "torch_version": torch.__version__,
		"method": "CLS/EOT projected residual heads, all valid keys including special tokens, key mean",
		"global_features": "raw CLIP encode outputs",
		"text_kind": TEXT_KINDS[meta["dataset"]],
		"text_source": "tags_1k.npy + tag_vocabulary.json" if meta["dataset"] == "nuswide" else "texts.jsonl",
		"multiple_texts": "mean of independently encoded records",
		"eligible_count": len(eligible),
	}
	output.mkdir(parents = True, exist_ok = True)
	spec = output / "metadata.json"
	if spec.exists():
		require(read_json(spec) == signature, "输出目录的输入或提取配置不同，请使用新输出目录")
	else:
		require(not any(output.iterdir()), "输出目录已有其他内容，请使用新目录")
		write_json(spec, signature)
	directory = output / "features"
	directory.mkdir(exist_ok = True)
	split_out = output / "splits"
	split_out.mkdir(exist_ok = True)
	for name in ("classes.json", "protocol.json", *fold_files):
		shutil.copyfile(splits / name, split_out / name)
	report = {
		"status": "running", "selected": len(rows), "eligible": len(eligible),
		"processed": 0, "reused": 0, "truncated_text_records": 0,
		"image_check": "Pillow decoding during extraction"
	}
	write_json(output / "report.json", report)
	extractor = None
	try:
		model = load_encoder(checkpoint, device)
		extractor = HeadExtractor(model)
		tokenizer = SimpleTokenizer()
		for start in range(0, len(rows), args.batch_size):
			pending = []
			for row in rows[start:start + args.batch_size]:
				row = int(row)
				p = directory / f"{row:08d}.npy"
				if p.exists():
					data = np.load(p, allow_pickle = True).item()
					check_record(data, samples[row], labels[row])
					report["truncated_text_records"] += len(data["truncated_text_ids"])
					report["reused"] += 1
				else:
					pending.append(row)
			if pending:
				images = torch.stack(
					[preprocess_image(image_root / samples[r]["image_path"])
					 for r in pending]
					).to(device)
				image_heads, image_features = extractor.images(images)
				records = [texts[samples[r]["sample_id"]] for r in pending]
				flat = [t for group in records for t in group]
				all_heads, all_features, truncated = [], [], []
				# 文本单独分批，COCO 多描述不把 GPU 文本 batch 放大五倍。
				for offset in range(0, len(flat), args.batch_size):
					tokens, flags = tokenize([t["text"] for t in flat[offset:offset + args.batch_size]], tokenizer)
					th, tf = extractor.texts(tokens.to(device))
					all_heads.append(th.cpu())
					all_features.append(tf.cpu())
					truncated.extend(flags)
				th, tf = torch.cat(all_heads), torch.cat(all_features)
				image_heads, image_features = image_heads.cpu(), image_features.cpu()
				offset = 0
				for j, row in enumerate(pending):
					n = len(records[j])
					data = {
						"image_attn": image_heads[j:j + 1].numpy(),
						"text_attn": th[offset:offset + n].mean(0, keepdim = True).numpy(),
						"image_feat": image_features[j:j + 1].numpy(),
						"text_feat": tf[offset:offset + n].mean(0, keepdim = True).numpy(),
						"label": np.asarray(labels[row:row + 1], dtype = np.float32),
						"row_index": row, "sample_id": samples[row]["sample_id"],
						"text_ids": [t["text_id"] for t in records[j]],
						"truncated_text_ids": [t["text_id"] for t, flag in
																	 zip(records[j], truncated[offset:offset + n]) if flag],
					}
					offset += n
					check_record(data, samples[row], labels[row])
					p = directory / f"{row:08d}.npy"
					temp = p.with_suffix(".tmp")
					with temp.open("wb") as f:
						np.save(f, data, allow_pickle = True)
					temp.replace(p)
					report["processed"] += 1
					report["truncated_text_records"] += len(data["truncated_text_ids"])
			write_json(output / "report.json", report)
			print(f"{meta['dataset']}: {min(start + args.batch_size, len(rows))}/{len(rows)}", flush = True)
		with (output / "manifest.jsonl").open("w", encoding = "utf-8") as f:
			for row in rows:
				row = int(row)
				f.write(
					json.dumps(
						{
							"row_index": row, "sample_id": samples[row]["sample_id"],
							"feature_path": f"features/{row:08d}.npy"
						},
						ensure_ascii = False
						) + "\n"
					)
		report["status"] = "complete" if len(rows) == len(eligible) else "partial"
		write_json(output / "report.json", report)
	except Exception as exc:
		report.update(status = "failed", error = str(exc))
		write_json(output / "report.json", report)
		raise
	finally:
		if extractor is not None:
			extractor.close()
	print(json.dumps(report, ensure_ascii = False, indent = 2))


def main():
	parser = argparse.ArgumentParser(description = __doc__)
	parser.add_argument("--input", type = Path, required = True, help = "基础数据目录")
	parser.add_argument("--splits", type = Path, required = True, help = "已有 GZSL 划分目录")
	parser.add_argument("--output", type = Path, required = True, help = "特征输出目录；相同命令可继续提取")
	parser.add_argument("--image-root", type = Path, help = "图片根目录；默认读取基础数据 metadata.json")
	parser.add_argument(
		"--checkpoint", type = Path, default = Path("weights/ViT-B-16.pt"),
		help = "官方 ViT-B/16 权重；默认 weights/ViT-B-16.pt，缺失时自动下载"
		)
	parser.add_argument("--device", default = "cuda:0", help = "当前进程可见设备，例如 cuda:0 或 cpu")
	parser.add_argument("--batch-size", type = int, default = 16)
	parser.add_argument("--limit", type = int, default = 0, help = "仅测试前 N 个样本；0 为全部")
	run(parser.parse_args())


if __name__ == "__main__":
	main()
