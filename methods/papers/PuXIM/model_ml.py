"""PuXIM 图文适配：固定 CLIP 教师、三层净化重建及训练期局部交互。"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

# 当前复用 DePro 目录内的 CLIP 实现；这是代码依赖，不表示 PuXIM 调用 DePro 网络。
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "DePro" / "author"))
from clip import clip


# CLIP B/16：224×224 图像对应 196 个 patch，另有 1 个 CLS；局部宽度为 768。
# 返回 512 维全局投影及最后三层含 CLS 的序列，分别供检索和教师重建使用。
def visual_tokens(model, image, grad_checkpoint = False):
	v = model.visual
	x = v.conv1(image).flatten(2).transpose(1, 2)
	cls = v.class_embedding.to(x.dtype)[None, None].expand(len(x), 1, -1)
	x = v.ln_pre(torch.cat([cls, x], 1) + v.positional_embedding).transpose(0, 1)
	layers = []
	for i, block in enumerate(v.transformer.resblocks):
		x = (
			checkpoint(block, x, use_reentrant = False)
			if grad_checkpoint and torch.is_grad_enabled()
			else block(x)
		)
		# 当前骨干固定为 12 层 ViT-B/16，索引 9、10、11 对应最后三层。
		if i >= 9:
			layers.append(v.ln_post(x.transpose(0, 1)))
	return layers[-1][:, 0] @ v.proj, layers


class PuXIMML(nn.Module):
	def __init__(self, weights, classes, device):
		super().__init__()
		# 原草图/图像编码路径适配为 CLIP 图文学生，学生两侧均参与训练。
		self.student = clip.load(str(weights), device = device, jit = False)[0].float()
		# 教师仅提供类别语义和净化 patch；冻结公开 CLIP 是本项目与原文教师条件的差异。
		self.teacher = clip.load(str(weights), device = device, jit = False)[0].float()
		self.teacher.requires_grad_(False)
		self.teacher.eval()
		# classes 由训练入口传入本折已见类别；类别描述不替代样本 caption/tags。
		with torch.no_grad():
			prototypes = self.teacher.encode_text(
				clip.tokenize(["a photo of " + c for c in classes]).to(device)
			)
		self.register_buffer("prototypes", F.normalize(prototypes, dim = -1))
		# 新增局部接口：文本 token 为 512 维，投影到教师 patch 的 768 维后进行交互。
		self.text_to_patch = nn.Linear(512, 768)
		# batch_first 保证 [批次, 序列, 通道] 的解释一致，四层四头 decoder 只在训练期使用。
		layer = nn.TransformerDecoderLayer(768, 4, 1024, batch_first = True)
		self.decoder = nn.TransformerDecoder(layer, 4)
		self.match = nn.Linear(768, 2)

	# 父模块切换训练模式时会递归修改子模块，因此每次都将冻结教师恢复为 eval。
	def train(self, mode = True):
		super().train(mode)
		self.teacher.eval()
		return self

	# 同时保留 EOT 全局表示和完整 token 序列：前者用于检索，后者用于训练期局部交互。
	def text_tokens(self, tokens):
		x = self.student.token_embedding(tokens) + self.student.positional_embedding
		x = x.transpose(0, 1)
		for block in self.student.transformer.resblocks:
			x = (
				checkpoint(block, x, use_reentrant = False)
				if self.training and torch.is_grad_enabled()
				else block(x)
			)
		x = self.student.ln_final(x.transpose(0, 1))
		# OpenAI CLIP 的 EOT 具有最大 token ID；投影后的全局向量为 [B, 512]。
		end = tokens.argmax(-1)
		global_features = (
				x[torch.arange(len(x), device = x.device), end] @ self.student.text_projection
		)
		# 仅屏蔽 EOT 之后的补齐位置；SOS、EOT 本身仍属于有效 token。
		padding = torch.arange(77, device = x.device)[None] > end[:, None]
		return global_features, x, padding

	# 根据训练标签净化教师图像特征；整个目标生成过程停止梯度，推理不调用。
	def purified_targets(self, image, labels):
		with torch.no_grad():
			_, layers = visual_tokens(self.teacher, image)
			projected = F.normalize(
				layers[-1][:, 1:] @ self.teacher.visual.proj, dim = -1
			)
			# 本适配使用普通 CLIP patch–类别余弦相似度，未调用作者的 CLIP Surgery。
			scores = projected @ self.prototypes.T
			# 全部正类等权参与，不选择首标签，也不读取未见查询标签。
			scores = (scores * labels[:, None]).sum(-1) / labels.sum(-1, keepdim = True)
			# 最后一层决定保留的前 30% patch，同一位置掩码复用于全部三层重建目标。
			keep = torch.zeros_like(scores, dtype = torch.bool)
			keep.scatter_(
				1,
				scores.topk(max(1, round(0.3 * scores.shape[1])), dim = 1).indices,
				True,
			)
			targets = []
			for layer in layers:
				patches = layer[:, 1:]
				mask = keep[:, :, None]
				# 每个通道仅在保留的空间位置上估计均值/方差，标准化后将其余位置置零。
				mean = (patches * mask).sum(1, keepdim = True) / mask.sum(1, keepdim = True)
				var = ((patches - mean).square() * mask).sum(
					1, keepdim = True
				) / mask.sum(1, keepdim = True)
				targets.append(((patches - mean) / torch.sqrt(var + 1e-6)) * mask)
		return targets

	# 三个目标联合优化：全局图文三元组 + 学生图像三层重建 + 局部图文匹配。
	def loss(self, image, tokens, labels):
		iv, layers = visual_tokens(self.student, image, True)
		tv, text, padding = self.text_tokens(tokens)
		targets = self.purified_targets(image, labels)
		negative = labels @ labels.T == 0
		if not negative.any(1).all():
			raise ValueError("Each training pair needs a label-disjoint negative")
		# 对每个 anchor 从本批真实无重叠负例中随机采样，不把其他多标签正例误判为负例。
		neg = torch.multinomial(negative.float(), 1).squeeze(1)
		# 文本为 anchor，原配图为正例，标签不相交图像为负例；此处使用未归一化输出。
		tri = F.triplet_margin_loss(tv, iv, iv[neg], margin = 2.0)
		# 去掉 CLS 后逐层 MSE；被净化为零的背景位置也计入重建损失。
		rec = sum(
			F.mse_loss(layer[:, 1:].float(), target.float())
			for layer, target in zip(layers, targets)
		)
		query = self.text_to_patch(text)
		# 局部 token 重排不改变配对关系；padding 必须同步重排，避免补齐词参与交互。
		order = torch.randperm(query.shape[1], device = query.device)
		query = query[:, order]
		padding = padding[:, order]
		# memory 来自冻结教师最后一层净化特征；零值 patch 仍保留位置，未额外屏蔽。
		memory = targets[-1][
			:, torch.randperm(targets[-1].shape[1], device = query.device)
		]
		# 同一文本配正/负图像组成 2B 个样本；query 是学生文本，memory 是教师图像。
		decoded = self.decoder(
			torch.cat([query, query]),
			torch.cat([memory, memory[neg]]),
			tgt_key_padding_mask = torch.cat([padding, padding]),
		)
		# self-attention 屏蔽 padding 的键，池化再排除 padding 查询位置的输出。
		valid = (~torch.cat([padding, padding]))[:, :, None]
		pooled = (decoded * valid).sum(1) / valid.sum(1)
		# 前 B 个是真实配对（1），后 B 个是标签不相交配对（0），以二分类监督交互。
		truth = torch.cat(
			[
				torch.ones(len(image), device = image.device),
				torch.zeros(len(image), device = image.device),
			]
		).long()
		inter = F.cross_entropy(self.match(pooled), truth)
		# 保留当前适配的固定损失权重；检索表示本身不经过匹配分类头。
		return tri + 0.05 * rec + 0.1 * inter, {
			"triplet": tri,
			"reconstruction": rec,
			"interaction": inter,
		}

	# 推理只调用对应学生编码器并做 L2 归一化，无配对模态、教师、掩码或交互 decoder。
	def encode(self, value, modality):
		vector = (
			visual_tokens(self.student, value)[0]
			if modality == "image"
			else self.text_tokens(value)[0]
		)
		return F.normalize(vector, dim = -1)
