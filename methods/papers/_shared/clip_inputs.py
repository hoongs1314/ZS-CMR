import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image

TEXT_KINDS = { "mirflickr": "tags", "nuswide": "tags_1k", "coco": "caption" }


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
	protocol = read_json(splits / "protocol.json")
	dataset = meta["dataset"]
	require(dataset in TEXT_KINDS, f"不支持的数据集: {dataset}")
	require(protocol["dataset"] == dataset, "基础数据与划分的数据集不同")
	require(protocol["text_kind"] == TEXT_KINDS[dataset], "文本种类与当前协议不符")
	hashes = { }
	for name, expected in protocol["sources_sha256"].items():
		hashes[name] = sha256(base / name)
		require(hashes[name] == expected, f"基础数据已改变，请重新生成划分: {name}")
	classes = read_json(splits / "classes.json")
	labels = np.load(splits / "labels_task.npy", mmap_mode = "r", allow_pickle = False)
	raw_labels = np.load(base / "labels.npy", mmap_mode = "r", allow_pickle = False)
	columns = [c["source_column"] for c in classes["columns"]]
	require(labels.ndim == 2 and labels.shape[1] == len(columns), "任务标签维度错误")
	require(np.array_equal(labels, raw_labels[:, columns]), "任务标签与原始标签不对应")
	folds = { }
	for n in range(1, 4):
		with np.load(splits / f"fold_{n}.npz", allow_pickle = False) as f:
			folds[n] = { k: f[k] for k in f.files }
	eligible = np.sort(folds[1]["eligible"])
	require(len(np.unique(eligible)) == len(eligible), "eligible 行号重复")
	require(
		len(eligible) > 0 and eligible.min() >= 0 and eligible.max() < len(labels),
		"eligible 行号越界或为空"
		)
	for f in folds.values():
		require(np.array_equal(eligible, np.sort(f["eligible"])), "三折 eligible 不一致")
		for key in ("train", "query", "gallery"):
			require(np.isin(f[key], eligible).all(), f"{key} 中存在未纳入提取的样本")
		require(
			not np.any(labels[f["train"]][:, f["unseen_columns"]]),
			"训练样本包含未见类别"
			)
	with np.load(base / "subsets.npz", allow_pickle = False) as subsets:
		require(
			np.array_equal(eligible, np.sort(subsets[protocol["input_subset"]])),
			"eligible 与基础数据子集不同"
			)
	wanted = set(eligible.tolist())
	samples = { }
	for count, item in enumerate(json_lines(base / "samples.jsonl")):
		require(item["row_index"] == count, "samples.jsonl 全局行号不连续")
		if count in wanted:
			samples[count] = item
	require(count + 1 == len(labels), "样本数与标签行数不同")
	require(len(samples) == len(eligible), "缺少样本记录")
	ids = { s["sample_id"] for s in samples.values() }
	require(len(ids) == len(samples), "sample_id 重复")
	texts = { sid: [] for sid in ids }
	if dataset == "nuswide":
		# 1k 标签矩阵和词表是结构化文本源，不依赖 raw_tags 日志。
		vocabulary = read_json(base / "tag_vocabulary.json")
		tags = np.load(base / "tags_1k.npy", mmap_mode = "r", allow_pickle = False)
		require(
			len(vocabulary) == 1000 and len(set(vocabulary)) == 1000 and
			tags.shape == (len(labels), 1000), "NUS 1k 标签矩阵或词表格式错误"
			)
		for name in ("tags_1k.npy", "tag_vocabulary.json"):
			hashes[name] = sha256(base / name)
		for row, sample in samples.items():
			values = tags[row]
			require(np.isin(values, [0, 1]).all(), "NUS 1k 标签矩阵含非二值元素")
			text = " ".join(vocabulary[j] for j in np.flatnonzero(values))
			require(bool(text), f"空 1k 标签: {sample['sample_id']}")
			text_ids = [t for t in sample["text_ids"] if t.endswith(":tags_1k")]
			require(len(text_ids) == 1, "NUS 1k 文本引用不唯一")
			texts[sample["sample_id"]].append(
				{
					"text_id": text_ids[0], "sample_id": sample["sample_id"],
					"kind": "tags_1k", "text": text,
				}
			)
	else:
		for t in json_lines(base / "texts.jsonl"):
			if t["sample_id"] in ids and t["kind"] == TEXT_KINDS[dataset]:
				require(bool(t["text"].strip()), f"空文本: {t['text_id']}")
				texts[t["sample_id"]].append(t)
	for s in samples.values():
		ts = texts[s["sample_id"]]
		require(bool(ts), f"缺少指定种类文本: {s['sample_id']}")
		require(len({ t["text_id"] for t in ts }) == len(ts), "重复 text_id")
		require(all(t["text_id"] in s["text_ids"] for t in ts), "文本与样本引用不匹配")
		if dataset != "coco":
			require(len(ts) == 1, f"标签文本应当每图一条: {s['sample_id']}")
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
