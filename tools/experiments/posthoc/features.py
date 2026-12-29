"""复用阶段1的样本对齐和归一化，只从固定train名单提取拟合输入。"""
import numpy as np


def training_pairs(features, split, limit = None, seed = 2026):
	from evaluation.api import positions
	rows = np.asarray(split['train'])
	if limit is not None:
		if not 2 <= limit <= len(rows):
			raise ValueError('fit-limit必须介于2与固定训练数之间')
		# 仅用于明确标记的pilot；不改变持久化v2索引。
		rows = rows[np.random.default_rng(seed).permutation(len(rows))[:limit]]
	at = positions(split['train'], rows)
	# v1 训练集本来就在图库中，两个协议都严格禁止用查询行拟合
	from tools.runtime.config import PROTOCOL
	forbidden = split['query'] if PROTOCOL == 'v1' else np.r_[split['query'],split['gallery']]
	if np.intersect1d(rows, forbidden).size:
		raise ValueError('拟合名单与查询重叠')
	return features['train_image'][at], features['train_text'][at], rows


def matrix(x):
	x = np.asarray(x)
	if x.ndim != 2 or not len(x) or x.dtype.kind != 'f' or not np.isfinite(x).all():
		raise ValueError('需要非空、有限的二维浮点特征')
	return x


def paired(image, text, bits):
	image, text = matrix(image), matrix(text)
	if image.shape != text.shape or len(image) < 2 or bits < 1:
		raise ValueError('需要对齐的图文训练对及正整数码长')
	return image, text


def pack(codes):
	if not np.isin(codes, [-1, 1]).all():
		raise ValueError('哈希码必须严格为-1/+1')
	return np.packbits(codes > 0, axis = 1, bitorder = 'little')


def unpack(packed, bits):
	return (2 * np.unpackbits(packed, axis = 1, count = bits, bitorder = 'little').astype(np.int8) - 1)


def diagnostics(codes):
	p = (codes > 0).mean(0)
	entropy = -(p * np.log2(np.maximum(p, 1e-30)) + (1 - p) * np.log2(np.maximum(1 - p, 1e-30)))
	unique = len(np.unique(pack(codes), axis = 0))
	canonical = codes * codes[:1]  # 将互补位视为相同信息。
	return dict(
		mean_bit_entropy = float(entropy.mean()), constant_bits = int(((p == 0) | (p == 1)).sum()),
		redundant_bits = int(codes.shape[1] - len(np.unique(canonical.T, axis = 0))),
		unique_codes = unique, collision_fraction = float(1 - unique / len(codes))
		)
