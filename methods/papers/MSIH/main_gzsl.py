"""MSIH：固定协议的 多标签 GZSL 入口。"""
import argparse
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import sys
import tempfile
import os
import shutil
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from tools.runtime.config import PROTOCOL
from adapter import add_reconstruction_arguments, reconstruction_options
from gzsl_data import FrozenHeadSource, FeatureDataset, check_features, load_bundle, require
from evaluation.metrics.hashing import evaluate_direction_v11


def model_config(dataset, cli):
	# NUS/COCO 来自作者对应脚本；MIR 是新增数据集，使用 NUS 配置作为固定起点。
	name = { "nuswide": "NUSWIDE", "coco": "MSCOCO", "mirflickr": "MIRFlickr" }[dataset]
	coco = dataset == "coco"
	config = SimpleNamespace(
		GZSL = True, seed = getattr(cli, "seed", 2026), DATASET_NAME = name, CODE_LEN = cli.bits, NUM_LAYER = 1, NHEAD = 1,
		DROPOUT = 0.5, ACT = "gelu", HARD_MASK = "True", GLOBAL_CONCAT = "False",
		GLOBAL_CONCAT_Learned = "False", LR = 0.001, WD = 1e-5,
		TEMPERATURE = 0.3 if coco else 0.5, hard_mask_threshold = 0.3 if coco else 0.8,
		MASK_PROB = 0.2, sparse_softmax_threshold = 0.5,
		lambda1 = 1.0, lambda2 = 10.0, lambda3 = 1.0, a1 = 0.01,
		EVAL_INTERVAL = 10 if coco else 1,
		EPOCHS_SELECT = cli.epochs if cli.epochs is not None else (100 if coco else 10),
		device = cli.device,
	)
	# 旧基线检查点没有此字段，保持默认配置可直接恢复。
	if getattr(cli, "token_mixup", "linear") != "linear":
		config.token_mixup = cli.token_mixup
	reconstruction_mode, gan_weight = reconstruction_options(cli)
	# 仅记录变体配置以兼容原版检查点
	if reconstruction_mode != "original":
		config.reconstruction_mode = reconstruction_mode
	if gan_weight is not None:
		config.gan_weight = gan_weight
		config.gan_lr = 1e-4
	return config


def make_models(config, masks = None):
	from models.model_head_select_g import ImgNet, TxtNet
	image, text = ImgNet(config).to(config.device), TxtNet(config).to(config.device)
	for model in (image, text):
		model.set_alpha(0)
	if masks is not None:
		for model, mask in zip((image, text), masks):
			require(mask.ndim == 1 and int(mask.sum()) > 0, "D3 selected no heads; review the hard-mask threshold")
			model.hard_mask = mask.to(config.device)
			model.update_mask()
	return image, text


def train_epoch(trainer, models, loader, optimizers, discriminator = None, d_optimizer = None):
	image, text = models
	cfg = trainer.args
	keep_cross_restore = getattr(cfg, "reconstruction_mode", "original") in ("original", "gan-add")
	for model in models:
		model.train()
	total, count = 0.0, 0
	for ia, ta, ig, tg, _, _ in loader:
		ia, ta, ig, tg = (value.to(trainer.args.device) for value in (ia, ta, ig, tg))
		if getattr(trainer.args, "token_mixup", "linear") == "linear":
			im, tm, igm, tgm, _ = trainer.mixup_data(ia, ta, ig, tg)
			ih, ir, _, _ = image(ia, ig, im)
			th, tr, _, _ = text(ta, tg, tm)
		else:
			# 两个模态使用相同的批内搭档，重构目标按各自实际替换的头数生成。
			partners = torch.randperm(len(ia), device=ia.device)
			ih, ir, igm, _ = image(ia, ig, partners=partners)
			th, tr, tgm, _ = text(ta, tg, partners=partners)
		entropy = torch.zeros((), device = ia.device)
		for model in models:
			for parameter in model.mask.parameters():
				if parameter.requires_grad:
					prob = F.softmax(parameter.reshape(-1), dim = 0)
					entropy = entropy - torch.sum(prob * torch.log(prob + 1e-10))
		# 与作者 train() 保持一致：跨模态对比、重建及软掩码熵。
		contrastive = trainer.contrastiveLoss(ih, th, trainer.args.TEMPERATURE)
		contrastive_restore = trainer.contrastiveLoss(ir, tr, trainer.args.TEMPERATURE)
		ig, tg = torch.cat((ig, igm)), torch.cat((tg, tgm))
		restore = F.mse_loss(ir, ig) + F.mse_loss(tr, tg)
		loss = contrastive + cfg.lambda1 * contrastive_restore + cfg.lambda2 * restore
		if keep_cross_restore:
			cross_restore = F.mse_loss(ir, tg) + F.mse_loss(tr, ig)
			loss = loss + cfg.lambda3 * cross_restore
		loss = loss + cfg.a1 * entropy
		if discriminator is not None:
			# 先用已分离的重构向量更新判别器
			d_optimizer.zero_grad(set_to_none = True)
			d_loss = discriminator.discriminator_loss(ir, tr, ig, tg)
			require(bool(torch.isfinite(d_loss).item()), "Nonfinite discriminator loss")
			d_loss.backward()
			d_optimizer.step()

			# 重新打分并保留对图文重构向量的梯度
			discriminator.requires_grad_(False)
			loss = loss + cfg.gan_weight * discriminator.generator_loss(ir, tr, ig, tg)
		require(bool(torch.isfinite(loss).item()), "Nonfinite training loss")
		for optimizer in optimizers:
			optimizer.zero_grad()
		loss.backward()
		for optimizer in optimizers:
			optimizer.step()
		if discriminator is not None:
			discriminator.requires_grad_(True)
		total += float(loss.detach()) * len(ia)
		count += len(ia)
	return total / count


def save_checkpoint(path, models, optimizers, epoch, config, fingerprint, cli,
		discriminator = None, d_optimizer = None):
	state = {
		"models": [model.state_dict() for model in models],
		"masks": [model.hard_mask.detach().cpu() for model in models],
		"optimizers": [optimizer.state_dict() for optimizer in optimizers],
		"epoch": epoch, "config": vars(config), "fingerprint": fingerprint,
		"fold": cli.fold, "seed": cli.seed, "batch_size": cli.batch_size,
		"numpy_rng": np.random.get_state(), "python_rng": random.getstate(),
		"torch_rng": torch.get_rng_state(),
		"cuda_rng": torch.cuda.get_rng_state(config.device),
	}
	if discriminator is not None:
		state["discriminator"] = discriminator.state_dict()
		state["discriminator_optimizer"] = d_optimizer.state_dict()
	temporary = path.with_suffix(".tmp")
	torch.save(state, temporary)
	temporary.replace(path)


@torch.no_grad()
def encode(models, loader, device):
	image_codes, text_codes = [], []
	for model in models:
		model.eval()
	for ia, ta, ig, tg, _, _ in loader:
		for model, heads, global_feat, destination in (
				(models[0], ia, ig, image_codes), (models[1], ta, tg, text_codes)
		):
			values = model(heads.to(device), global_feat.to(device))[0]
			require(bool(torch.isfinite(values).all().item()), "Nonfinite hash output")
			# 零值约定为 +1，确保每位只有两个取值。
			destination.append(torch.where(values >= 0, 1, -1).to(torch.int8).cpu().numpy())
	return np.concatenate(image_codes), np.concatenate(text_codes)


def run(cli):
	"""按指定阶段加载固定划分 并训练或核对单折"""
	require(cli.batch_size >= 2 and cli.eval_batch_size >= 1 and cli.workers >= 0, "Invalid batch size/workers")
	require(cli.epochs is None or cli.epochs > 0, "epochs must be positive")
	stream = None
	if cli.head_source == "stream":
		stream = FrozenHeadSource(cli.splits, cli.fold, cli.device)
		labels, split, fingerprint = stream.labels, stream.split, stream.fingerprint
		metadata = {"dataset": cli.splits.name}
	else:
		root, labels, split, metadata, fingerprint = load_bundle(cli.features, cli.splits, cli.fold)
	fingerprint["stage"] = cli.stage
	if cli.stage == "inner":
		# 内层只允许正式训练池内的图文 需保留含已见查询用于同分判定
		split = dict(eligible=np.union1d(split["train"], split["inner_query_all"]) if PROTOCOL=="v1" else split["train"], train=split["inner_train"], query=split["inner_query_all"],
		             gallery=split["inner_gallery"], seen_columns=split["inner_seen_columns"],
		             unseen_columns=split["heldout_columns"])
	if stream is None:
		checked = check_features(root, labels, split, full = cli.full_check)
	else:
		# 抽检图文仅做连接检查 不使用评价输出决定训练配置
		rows = split["eligible"] if cli.full_check else np.array([split[k][0] for k in ("train","query","gallery")])
		decoded = sum(len(batch[0]) for batch in stream.batches(rows))
		checked = dict(source="frozen_clip_stream", decoded=decoded, full_feature_check=cli.full_check,
		               **{k:len(split[k]) for k in ("eligible","train","query","gallery")})
	print(json.dumps(checked, indent = 2), flush = True)
	if cli.mode == "check":
		return
	require(cli.output is not None, "--output is required for training/evaluation")
	device = torch.device(cli.device)
	require(device.type == "cuda" and device.index is not None, "Use an explicit CUDA device, e.g. cuda:0")
	require(torch.cuda.is_available() and device.index < torch.cuda.device_count(), "Requested GPU is unavailable")
	torch.cuda.set_device(device)
	print(f"Device: {device} {torch.cuda.get_device_name(device)}", flush = True)
	cli.device = str(device)
	config = model_config("coco" if metadata["dataset"]=="coco2017" else metadata["dataset"], cli)
	output = Path(cli.output).resolve()
	output.mkdir(parents = True, exist_ok = True)
	checkpoint = output / "last.pt"
	restoring = cli.resume or cli.mode == "eval"
	state = None
	if restoring and checkpoint.is_file():
		state = torch.load(checkpoint, map_location = "cpu", weights_only=False)
		require(state["fingerprint"] == fingerprint and state["fold"] == cli.fold, "Checkpoint dataset/split mismatch")
		require(state["seed"] == cli.seed and state["batch_size"] == cli.batch_size, "Checkpoint seed/batch size mismatch")
		old_config = dict(state["config"])
		new_config = dict(vars(config))
		old_config.pop("device")
		new_config.pop("device")
		require(old_config == new_config, "Checkpoint configuration mismatch")
	elif restoring:
		# 第一轮保存检查点之前中断时，验证配置后重新开始，保留原日志。
		require(cli.mode == "train" and (output / "run.json").is_file(), "No checkpoint to resume")
		previous = json.loads((output / "run.json").read_text(encoding = "utf-8"))
		require(
			previous["fingerprint"] == fingerprint and previous["fold"] == cli.fold
			and previous["seed"] == cli.seed, "Incomplete run dataset/seed mismatch"
			)
		old_config, new_config = dict(previous["config"]), dict(vars(config))
		old_config.pop("device")
		new_config.pop("device")
		require(old_config == new_config, "Incomplete run configuration mismatch")
		history = output / "train.jsonl"
		require(
			not history.exists() or history.stat().st_size == 0,
			"Training history exists but checkpoint is missing; recover last.pt first"
			)
		print("No completed epoch checkpoint; restarting the interrupted first epoch.", flush = True)
	else:
		require(
			not checkpoint.exists() and not (output / "run.json").exists(),
			"Output already contains a run; use --resume or another --output"
			)
	from transformers import set_seed
	from trainer.trainer_g_folder import Trainer
	require(cli.seed == 2026, "seed must be 2026")
	set_seed(cli.seed)
	# 复用作者的 D3、mixup 和损失函数，绕过作者固定路径的 BaseTrainer 初始化。
	trainer = Trainer.__new__(Trainer)
	trainer.args = config
	models = make_models(config, state["masks"] if state else None)
	if cli.mode == "train":
		train_data = stream.training_data(split["train"]) if stream else FeatureDataset(root, split["train"], labels)
	if state:
		for model, weights in zip(models, state["models"]):
			model.load_state_dict(weights)
			model.set_alpha(state["epoch"] - 1)
	elif stream:
		# 训练特征已在内存 用同一数组为 D³ 选头 不再生成第二份临时文件
		trainer.I_tr_source, trainer.T_tr_source = [t.numpy() for t in train_data.tensors[:2]]
		for model, select in zip(models, (trainer.load_image_init_mask, trainer.load_text_init_mask)):
			mask = select()
			require(int(mask.sum()) > 0, "D3 selected no heads")
			model.hard_mask = mask.to(device)
			model.update_mask()
		del trainer.I_tr_source, trainer.T_tr_source
	else:
		# 大折两块特征合计超过 31 GiB 使用本次任务独占的磁盘映射保持全部训练行
		# 大折优先在输出盘进行 若空间不足则检查共享内存盘 绝不截断训练样本
		required = len(train_data) * (144 + 96) * 512 * 4 + 2 * 1024 ** 3
		custom = os.getenv("ZS_CMR_D3_TEMP")
		candidates = [Path(custom).expanduser()] if custom else [output, Path("/dev/shm")]
		scratch = next((p for p in candidates if p.is_dir() and os.access(p, os.W_OK)
		                and shutil.disk_usage(p).free >= required), None)
		require(scratch is not None, f"D³ 临时空间不足，请指定至少 {required / 1024**3:.1f} GiB 的 ZS_CMR_D3_TEMP")
		with tempfile.TemporaryDirectory(dir=scratch, prefix="d3_") as temp:
			trainer.I_tr_source = np.memmap(Path(temp)/"image.bin", mode="w+", dtype=np.float32, shape=(len(train_data), 144, 512))
			trainer.T_tr_source = np.memmap(Path(temp)/"text.bin", mode="w+", dtype=np.float32, shape=(len(train_data), 96, 512))
			for index in range(len(train_data)):
				ia, ta, _, _, _, _ = train_data[index]
				trainer.I_tr_source[index], trainer.T_tr_source[index] = ia.numpy(), ta.numpy()
			# 仅使用纯已见训练样本；不读取查询或检索库特征来选择 head。
			for model, select in zip(models, (trainer.load_image_init_mask, trainer.load_text_init_mask)):
				mask = select()
				require(int(mask.sum()) > 0, "D3 selected no heads; review the hard-mask threshold")
				model.hard_mask = mask.to(device)
				model.update_mask()
			del trainer.I_tr_source, trainer.T_tr_source
	optimizers = [torch.optim.Adam(model.parameters(), lr = config.LR, weight_decay = config.WD) for model in models]
	discriminator = d_optimizer = None
	if cli.mode == "train" and hasattr(config, "gan_weight"):
		from models.pair_discriminator import PairDiscriminator
		# 避免判别器初始化改变数据打乱和 mixup 的随机序列
		with torch.random.fork_rng(devices = []):
			discriminator = PairDiscriminator()
		discriminator = discriminator.to(device)
		d_optimizer = torch.optim.Adam(discriminator.parameters(), lr = config.gan_lr)
		if state:
			discriminator.load_state_dict(state["discriminator"])
			d_optimizer.load_state_dict(state["discriminator_optimizer"])
	if state:
		for optimizer, saved in zip(optimizers, state["optimizers"]):
			optimizer.load_state_dict(saved)
		np.random.set_state(state["numpy_rng"])
		random.setstate(state["python_rng"])
		torch.set_rng_state(state["torch_rng"])
		torch.cuda.set_rng_state(state["cuda_rng"], device)
	info = {
		"protocol": PROTOCOL,
		"dataset": metadata["dataset"], "fold": cli.fold, "seed": cli.seed,
		"config": vars(config), "fingerprint": fingerprint,
		"feature_check": checked, "torch": torch.__version__,
		"hard_mask_heads": [int(model.hard_mask.sum()) for model in models],
		"checkpoint_selection": "fixed final epoch; no query-label-based selection",
		"mirflickr": "extension with NUS defaults and 8 clusters" if metadata["dataset"] == "mirflickr" else None,
	}
	(output / "run.json").write_text(json.dumps(info, indent = 2), encoding = "utf-8")
	if cli.mode == "train":
		loader = DataLoader(
			train_data, batch_size = cli.batch_size,
			shuffle = True, num_workers = cli.workers, pin_memory = True
			)
		start = state["epoch"] if state else 0
		for epoch in range(start, config.EPOCHS_SELECT):
			for model in models:
				model.set_alpha(epoch)
			loss = train_epoch(trainer, models, loader, optimizers, discriminator, d_optimizer)
			if (epoch + 1) % config.EVAL_INTERVAL == 0 or epoch == 0:
				for model in models:
					with torch.no_grad():
						model.mask.mask.copy_(trainer.sparse_softmax(model.mask.mask))
			save_checkpoint(
				checkpoint, models, optimizers, epoch + 1, config, fingerprint, cli, discriminator, d_optimizer
				)
			with (output / "train.jsonl").open("a", encoding = "utf-8") as history_file:
				history_file.write(json.dumps({ "epoch": epoch + 1, "loss": loss }) + "\n")
			print(f"Epoch {epoch + 1}/{config.EPOCHS_SELECT} loss={loss:.6f}; checkpoint saved", flush = True)
		del loader, train_data
	# 按样本分批编码；内存中只保留哈希码，不堆积整库 head 特征。
	codes = { }
	for subset in (("query", "gallery", "excluded") if PROTOCOL=="v2" and cli.stage=="formal" and cli.bits==32 else ("query", "gallery")):
		rows = np.sort(split[subset])
		loader = stream.batches(rows, min(cli.eval_batch_size,48)) if stream else DataLoader(
			FeatureDataset(root, rows, labels), batch_size = cli.eval_batch_size,
			shuffle = False, num_workers = cli.workers, pin_memory = True
			)
		codes[subset] = encode(models, loader, device)
		print(f"Encoded {subset}: {len(rows)}", flush = True)
	qrows, grows = np.sort(split["query"]), np.sort(split["gallery"])
	result = {
		"epoch": (state["epoch"] if cli.mode == "eval" else config.EPOCHS_SELECT),
		"protocol": PROTOCOL, "stage": cli.stage, "ties": "expected AP",
		"fingerprint": fingerprint, "fold": cli.fold, "bits": cli.bits
	}
	for name, qi, gi in (("I2T", 0, 1), ("T2I", 1, 0)):
		result[name], _ = evaluate_direction_v11(
			codes["query"][qi], codes["gallery"][gi],
			labels[qrows], labels[grows],
			split["seen_columns"], split["unseen_columns"], device
			)
	np.savez_compressed(
		output / "hash_codes.npz", stage=cli.stage, protocol=PROTOCOL, seed=cli.seed, manifest_id=fingerprint["manifest_id"],
		**(dict(excluded_rows=np.sort(split["excluded"]), excluded_image=codes["excluded"][0],
		        excluded_text=codes["excluded"][1]) if "excluded" in codes else {}),
		query_rows = qrows, gallery_rows = grows, fold=cli.fold, dataset=Path(cli.splits).name,
		query_image = codes["query"][0], query_text = codes["query"][1],
		gallery_image = codes["gallery"][0], gallery_text = codes["gallery"][1]
		)
	(output / "metrics.json").write_text(json.dumps(result, indent = 2), encoding = "utf-8")
	print(json.dumps(result, indent = 2), flush = True)


def parse_args():
	parser = argparse.ArgumentParser(description = __doc__)
	parser.add_argument("--head-source", choices=("cache","stream"), default="cache")
	parser.add_argument("--features", required = True, type = Path)
	parser.add_argument("--splits", required = True, type = Path)
	parser.add_argument("--output", type = Path)
	parser.add_argument("--mode", choices = ("check", "train", "eval"), default = "check")
	parser.add_argument("--fold", type = int, default = 1)
	parser.add_argument("--bits", type = int, choices = (16, 32, 64, 128), default = 32)
	parser.add_argument("--device", default = "cuda:0")
	parser.add_argument("--token-mixup", choices=("linear", "random-head", "response-head"), default="linear")
	parser.add_argument("--epochs", type = int)
	parser.add_argument("--seed", type = int, default = 2026)
	parser.add_argument("--batch-size", type = int, default = 128)
	parser.add_argument("--eval-batch-size", type = int, default = 256)
	parser.add_argument("--workers", type = int, default = 0)
	parser.add_argument("--stage", choices=("inner","formal"), default="formal")
	parser.add_argument("--full-check", action = "store_true", help = "Decode and validate every feature file")
	parser.add_argument("--resume", action = "store_true", help = "Resume from output/last.pt at the last saved epoch")
	add_reconstruction_arguments(parser)
	args = parser.parse_args()
	try:
		reconstruction_options(args)
	except ValueError as exc:
		parser.error(str(exc))
	return args


if __name__ == "__main__":
	run(parse_args())
