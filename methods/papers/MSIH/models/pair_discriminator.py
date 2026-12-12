"""判别原始或重构的 CLIP 图文特征对。"""
from torch import nn
import torch.nn.functional as F


class PairDiscriminator(nn.Module):
	def __init__(self):
		"""构建共享的图文判别器。"""
		super().__init__()
		self.classifier = nn.Sequential(nn.Linear(512, 128), nn.LeakyReLU(0.2), nn.Linear(128, 1))

	def forward(self, image_feat, text_feat):
		"""计算每个图文对的判别分数。"""
		image_unit = F.normalize(image_feat, dim = -1)
		text_unit = F.normalize(text_feat, dim = -1)
		# 仅在判别器内归一化以减少向量长度对真假判断的影响
		pair_features = 512.0 * (image_unit * text_unit)
		return self.classifier(pair_features).squeeze(-1)

	def discriminator_loss(self, image_restore, text_restore, image_target, text_target):
		"""计算参考对与两种重构对的真假损失。"""
		real = self(image_target, text_target)
		fake_image = self(image_restore.detach(), text_target)
		fake_text = self(image_target, text_restore.detach())
		real_loss = F.softplus(-real).mean()
		fake_loss = 0.5 * (F.softplus(fake_image).mean() + F.softplus(fake_text).mean())
		return 0.5 * (real_loss + fake_loss)

	def generator_loss(self, image_restore, text_restore, image_target, text_target):
		"""计算两种重构对被判为真实的损失。"""
		image_score = self(image_restore, text_target)
		text_score = self(image_target, text_restore)
		return 0.5 * (F.softplus(-image_score).mean() + F.softplus(-text_score).mean())
