import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image

TEXT_KINDS = { "mirflickr": "tags", "nuswide": "tags_1k", "coco": "caption", "coco2017": "caption" }


def sha256(path):
	h = hashlib.sha256()
	with Path(path).open("rb") as f:
		for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
			h.update(chunk)
	return h.hexdigest()


def read_json(path):
	return json.loads(Path(path).read_text(encoding = "utf-8"))


def write_json(path, obj):
	path = Path(path)
	temp = path.with_suffix(path.suffix + ".tmp")
	temp.write_text(json.dumps(obj, ensure_ascii = False, indent = 2) + "\n", encoding = "utf-8")
	temp.replace(path)


def json_lines(path):
	with Path(path).open(encoding = "utf-8") as f:
		for line in f:
			if line.strip():
				yield json.loads(line)


def require(ok, message):
	if not ok:
		raise ValueError(message)


def prepare_inputs(base, splits):
	"""只接受既有划分，检查全局行号和任务标签，不重新分配类别。"""
	meta = read_json(base / "metadata.json")
	dataset = meta["dataset"]
	require(dataset in TEXT_KINDS, f"不支持的数据集: {dataset}")
	from tools.data_access.fixed_splits import validate_splits
	from tools.data_access.fixed_splits import load_pairs
	ds = "coco2017" if dataset=="coco" else dataset
	labels, eligible, _ = validate_splits(splits, ds)
	pairs = load_pairs(ds,base,eligible,splits.parent)
	hashes = {name:sha256(base/name) for name in ("samples.jsonl","texts.jsonl","labels.npy")}
	raw = np.load(base/"labels.npy",mmap_mode="r")
	columns = [c["source_column"] for c in read_json(splits/"classes.json")["columns"]]
	require(np.array_equal(labels,raw[:,columns]), "任务标签与原始标签不对应")
	samples = {p["row_index"]:p for p in pairs}
	texts = {p["sample_id"]:[dict(text_id=key,sample_id=p["sample_id"],kind=TEXT_KINDS[dataset],text=text)
	         for key,text in zip(p["text_ids"],p["texts"])] for p in pairs}
	return meta, labels, eligible, samples, texts, hashes


def preprocess_image(path, size = 224):
	"""与 OpenAI CLIP 的短边 Resize + CenterCrop + RGB + Normalize 对齐。"""
	with Image.open(path) as source:
		# 官方预处理不应用 EXIF 自动旋转，保持同样的像素语义。
		w, h = source.size
		new_size = (size, int(size * h / w)) if w <= h else (int(size * w / h), size)
		img = source.resize(new_size, Image.Resampling.BICUBIC)
		left, top = round((img.width - size) / 2), round((img.height - size) / 2)
		img = img.crop((left, top, left + size, top + size)).convert("RGB")
		array = np.array(img, dtype = np.float32) / 255.0
	x = torch.from_numpy(array).permute(2, 0, 1)
	mean = x.new_tensor([0.48145466, 0.4578275, 0.40821073])[:, None, None]
	std = x.new_tensor([0.26862954, 0.26130258, 0.27577711])[:, None, None]
	return (x - mean) / std


def tokenize(texts, tokenizer, context_length = 77):
	start = tokenizer.encoder["<|startoftext|>"]
	end = tokenizer.encoder["<|endoftext|>"]
	output = torch.zeros(len(texts), context_length, dtype = torch.long)
	truncated = []
	for i, text in enumerate(texts):
		tokens = [start] + tokenizer.encode(text) + [end]
		truncated.append(len(tokens) > context_length)
		tokens = tokens[:context_length]
		tokens[-1] = end
		output[i, :len(tokens)] = torch.tensor(tokens)
	return output, truncated



WEIGHT_SHA = "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f"

def load_encoder(checkpoint, device):
	from .vendor_clip.model import build_model
	with Path(checkpoint).open("rb") as f:
		state = torch.jit.load(f, map_location = "cpu").state_dict()
	model = build_model(state).float().eval().to(device)
	model.requires_grad_(False)
	require(
		len(model.visual.transformer.resblocks) == 12 and
		model.visual.transformer.resblocks[0].attn.num_heads == 12 and
		len(model.transformer.resblocks) == 12 and
		model.transformer.resblocks[0].attn.num_heads == 8 and
		model.text_projection.shape[1] == 512, "模型结构不符合 MSIH 接口"
		)
	return model
