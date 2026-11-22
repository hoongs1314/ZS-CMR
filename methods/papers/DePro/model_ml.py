"""DePro 图文适配：作者视觉 ASP/CP/UDP + 对称样本文本 ASP，保留四项匹配/DaTri及正则。"""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).parent / 'author'))
from methods.papers._shared.training_clip import clip
from methods.papers._shared.training_clip.model import Transformer
from methods.papers.DePro.author.src.algos.depro.DePro_visual import PromptedViT, VisualUDPGenerator
from methods.papers.DePro.author.src.algos.depro.DePro_textual import DomainPromptLearner, TextEncoder


def multilabel_ce(features, prototypes, labels):
	# 单标签 CE 的多正类扩展：对全部正类的对数概率等权平均，保留原温度。
	targets = labels / labels.sum(1, keepdim = True)
	return -(targets * F.log_softmax(
		F.normalize(features, dim = -1) @ F.normalize(prototypes, dim = -1).T / .07, dim = -1
		)).sum(1).mean()


def datri(features, labels, domains, margin = .5):
	f = F.normalize(features, dim = -1);
	scores = f @ f.T
	positive = (labels @ labels.T > 0) & (domains[:, None] != domains[None, :])
	negative = (labels @ labels.T == 0)
	valid = positive.any(1) & negative.any(1)
	if not valid.any(): raise ValueError('Batch has no valid cross-modal triplets')
	pos = scores.masked_fill(~positive, float('inf')).min(1).values
	neg = scores.masked_fill(~negative, -float('inf')).max(1).values
	return F.relu(margin - pos[valid] + neg[valid]).mean()


class TextASP(nn.Module):
	def __init__(self, width = 512, length = 4):
		super().__init__();
		self.meta = nn.Parameter(torch.randn(length, width) * .02)
		self.ln_pre = nn.LayerNorm(width);
		self.transformer = Transformer(width, 2, 8)
		self.ln_post = nn.LayerNorm(width);
		self.proj = nn.Parameter(torch.randn(width, width) * width ** -.5)

	def forward(self, x, padding):
		b = len(x);
		x = torch.cat([self.meta[None].expand(b, -1, -1), x], 1);
		x = self.ln_pre(x).transpose(0, 1)
		pad = F.pad(padding, (len(self.meta), 0), value = False)
		for block in self.transformer.resblocks:
			q = block.ln_1(x);
			x = x + block.attn(q, q, q, key_padding_mask = pad, need_weights = False)[0];
			x = x + block.mlp(block.ln_2(x))
		return self.ln_post(x.transpose(0, 1)[:, :len(self.meta)]) @ self.proj


class DeProML(nn.Module):
	def __init__(self, weights, classes, device):
		super().__init__()
		backbone, _ = clip.load(str(weights), device = device, jit = False);
		backbone = backbone.float()
		for p in backbone.parameters(): p.requires_grad_(False)
		self.backbone = backbone
		cfg = SimpleNamespace(
			VL_independent = True, vptNumTokens = 4, textNumTokens = 1, image_size = 224, generator_layer = 2,
			domain_specific_trick = False, disable_first_pre_ln = False, first_init = 'xavier', second_init = 'xavier',
			ln_trick = True
			)
		self.class_prompt = DomainPromptLearner(cfg, classes, backbone, device)
		self.class_encoder = TextEncoder(backbone)
		self.visual = PromptedViT(cfg, backbone, device, { 'image': 0, 'text': 1 }, { n: i for i, n in enumerate(classes) })
		self.visual_udp = VisualUDPGenerator(cfg, self.class_prompt, device)
		self.text_asp = TextASP().to(device)
		with torch.no_grad():
			fixed = backbone.encode_text(clip.tokenize(['a photo of a ' + c + '.' for c in classes]).to(device))
		self.register_buffer('fixed_prototypes', F.normalize(fixed, dim = -1))
		# 原作者 ln-trick 与输出投影；ASP 自有参数可训练，共享 patch embedding 保持冻结。
		for name, p in self.named_parameters():
			if any(key in name for key in ['.ln_', '.ln1', '.ln2', '.ln_pre', '.ln_post', '.ln_final']): p.requires_grad_(
				True
				)
		for p in self.text_asp.parameters(): p.requires_grad_(True)
		for name, p in self.visual.meta_net.named_parameters():
			if name.startswith(('vit.', 'proj', 'specific_')): p.requires_grad_(True)
		self.visual.prompt_embeddings.requires_grad_(True);
		self.visual.class_embedding.requires_grad_(True)
		self.visual.proj.requires_grad_(True);
		self.backbone.text_projection.requires_grad_(True)

	def encode_image_branches(self, image):
		# 不传查询类别；作者默认未启用 class/domain-specific mask。
		cp = self.visual.meta_net(image, self.visual.prompt_embeddings)
		a = self.visual.vit(self.visual.incorporate_visual_text_prompt(image, cp, None))
		b = self.visual.vit(self.visual.incorporate_visual_text_prompt(image, cp, self.visual_udp(image)))
		return F.normalize(a, dim = -1), F.normalize(b, dim = -1)

	def encode_text_branches(self, tokens):
		# 给 CP(4)+UDP(1) 预留位置；两分支使用相同文本内容，EOT 不被截掉。
		tokens = tokens.clone();
		end = tokens.argmax(-1);
		clipped = end > 71
		tokens[clipped, 71] = 49407;
		tokens[clipped, 72:] = 0;
		end = tokens.argmax(-1)
		x = self.backbone.token_embedding(tokens);
		padding = torch.arange(77, device = x.device)[None] > end[:, None]
		cp = self.text_asp(x + self.backbone.positional_embedding, padding)
		outputs = []
		for udp in [False, True]:
			prompt = torch.cat([self.class_prompt.ctx[None].expand(len(x), -1, -1), cp], 1) if udp else cp
			k = prompt.shape[1];
			seq = torch.cat([x[:, :1], prompt, x[:, 1:77 - k]], 1)
			seq = seq + self.backbone.positional_embedding
			out = self.backbone.transformer(seq.transpose(0, 1)).transpose(0, 1)
			out = self.backbone.ln_final(out)[
							torch.arange(len(x), device = x.device), end + k] @ self.backbone.text_projection
			outputs.append(F.normalize(out, dim = -1))
		return outputs

	def loss(self, image, tokens, labels):
		ia, ib = self.encode_image_branches(image);
		ta, tb = self.encode_text_branches(tokens)
		a = torch.cat([ia, ta]);
		b = torch.cat([ib, tb]);
		y = labels.repeat(2, 1)
		domains = torch.cat([torch.zeros(len(image), device = image.device), torch.ones(len(image), device = image.device)])
		learned = self.class_encoder(self.class_prompt(), self.class_prompt.tokenized_prompts)
		itm = multilabel_ce(b, learned, y);
		dec = multilabel_ce(a, self.fixed_prototypes, y)
		tri = datri(b, y, domains);
		tri_dec = datri(a, y, domains)
		# 论文式(8)使用每样本L2范数；作者发布版把此项放在no_grad且未加总，按论文补回。
		reg = torch.linalg.vector_norm(b - a.detach(), dim = -1).mean()
		parts = { 'itm': itm, 'decouple': dec, 'datri': tri, 'datri_decouple': tri_dec, 'regulation': reg }
		return sum(parts.values()), parts

	def encode(self, value, modality):
		a, b = self.encode_image_branches(value) if modality == 'image' else self.encode_text_branches(value)
		# 预先冻结融合方式；不在测试后选作者输出中的最高分。
		return F.normalize(torch.cat([a, b], dim = -1), dim = -1)
