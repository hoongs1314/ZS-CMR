"""PuXIM 图文适配：固定 CLIP 教师、三层净化重建及训练期局部交互。"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "DePro" / "author"))
from clip import clip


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
		if i >= 9:
			layers.append(v.ln_post(x.transpose(0, 1)))
	return layers[-1][:, 0] @ v.proj, layers


class PuXIMML(nn.Module):
	def __init__(self, weights, classes, device):
		super().__init__()
		self.student = clip.load(str(weights), device = device, jit = False)[0].float()
		self.teacher = clip.load(str(weights), device = device, jit = False)[0].float()
		self.teacher.requires_grad_(False)
		self.teacher.eval()
		with torch.no_grad():
			prototypes = self.teacher.encode_text(
				clip.tokenize(["a photo of " + c for c in classes]).to(device)
			)
		self.register_buffer("prototypes", F.normalize(prototypes, dim = -1))
		self.text_to_patch = nn.Linear(512, 768)
		layer = nn.TransformerDecoderLayer(768, 4, 1024, batch_first = True)
		self.decoder = nn.TransformerDecoder(layer, 4)
		self.match = nn.Linear(768, 2)

	def train(self, mode = True):
		super().train(mode)
		self.teacher.eval()
		return self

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
		end = tokens.argmax(-1)
		global_features = (
				x[torch.arange(len(x), device = x.device), end] @ self.student.text_projection
		)
		padding = torch.arange(77, device = x.device)[None] > end[:, None]
		return global_features, x, padding

	def purified_targets(self, image, labels):
		with torch.no_grad():
			_, layers = visual_tokens(self.teacher, image)
			projected = F.normalize(
				layers[-1][:, 1:] @ self.teacher.visual.proj, dim = -1
			)
			scores = projected @ self.prototypes.T
			# 全部正类等权参与，不选择首标签，也不读取未见查询标签。
			scores = (scores * labels[:, None]).sum(-1) / labels.sum(-1, keepdim = True)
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
				mean = (patches * mask).sum(1, keepdim = True) / mask.sum(1, keepdim = True)
				var = ((patches - mean).square() * mask).sum(
					1, keepdim = True
				) / mask.sum(1, keepdim = True)
				targets.append(((patches - mean) / torch.sqrt(var + 1e-6)) * mask)
		return targets

	def loss(self, image, tokens, labels):
		iv, layers = visual_tokens(self.student, image, True)
		tv, text, padding = self.text_tokens(tokens)
		targets = self.purified_targets(image, labels)
		negative = labels @ labels.T == 0
		if not negative.any(1).all():
			raise ValueError("Each training pair needs a label-disjoint negative")
		# 对每个 anchor 从本批真实无重叠负例中随机采样，不把其他多标签正例误判为负例。
		neg = torch.multinomial(negative.float(), 1).squeeze(1)
		tri = F.triplet_margin_loss(tv, iv, iv[neg], margin = 2.0)
		rec = sum(
			F.mse_loss(layer[:, 1:].float(), target.float())
			for layer, target in zip(layers, targets)
		)
		query = self.text_to_patch(text)
		order = torch.randperm(query.shape[1], device = query.device)
		query = query[:, order]
		padding = padding[:, order]
		memory = targets[-1][
			:, torch.randperm(targets[-1].shape[1], device = query.device)
		]
		decoded = self.decoder(
			torch.cat([query, query]),
			torch.cat([memory, memory[neg]]),
			tgt_key_padding_mask = torch.cat([padding, padding]),
		)
		valid = (~torch.cat([padding, padding]))[:, :, None]
		pooled = (decoded * valid).sum(1) / valid.sum(1)
		truth = torch.cat(
			[
				torch.ones(len(image), device = image.device),
				torch.zeros(len(image), device = image.device),
			]
		).long()
		inter = F.cross_entropy(self.match(pooled), truth)
		return tri + 0.05 * rec + 0.1 * inter, {
			"triplet": tri,
			"reconstruction": rec,
			"interaction": inter,
		}

	def encode(self, value, modality):
		vector = (
			visual_tokens(self.student, value)[0]
			if modality == "image"
			else self.text_tokens(value)[0]
		)
		return F.normalize(vector, dim = -1)
