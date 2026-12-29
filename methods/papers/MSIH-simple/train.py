"""在已有 CLIP 头特征上训练一折 MSIH。依赖 numpy、torch、torch-kmeans==0.2.0。"""

import sys
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from model import HashBranch, select_heads

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from methods.papers.MSIH.gzsl_data import FeatureDataset, load_bundle
from tools.runtime.config import split_dir


# 按本地 ZS-CMR 的目录约定读取数据，修改这里即可切换数据集和折号
DATA_ROOT = Path(os.getenv("ZS_CMR_DATA_ROOT", "~/datasets")).expanduser()
DATASET = "mirflickr"
FOLD = 1
BITS = 32
BATCH_SIZE = 128
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 每行依次是聚类数、选头比例、对比温度、训练轮数、掩码稀疏化间隔
SETTINGS = {
    "mirflickr": (8, 0.8, 0.5, 10, 1),
    "nuswide": (7, 0.8, 0.5, 10, 1),
    "coco2017": (27, 0.3, 0.3, 100, 10),
}


def load_train_data():
    """按固定训练行号读取配对的图文头特征和全局特征"""
    root = DATA_ROOT / "features" / f"{DATASET}_clip_heads"
    root, labels, split, _, _ = load_bundle(root, split_dir(DATASET), FOLD)
    rows = split["train"]
    source = FeatureDataset(root, rows, labels)

    # 一次读入本折，选头和后续每轮训练共用同一份特征
    tensors = {
        "image_attn": torch.empty(len(rows), 144, 512),
        "text_attn": torch.empty(len(rows), 96, 512),
        "image_feat": torch.empty(len(rows), 512),
        "text_feat": torch.empty(len(rows), 512),
    }
    for index in range(len(rows)):
        for tensor, value in zip(tensors.values(), source[index][:4]):
            tensor[index] = value
    return TensorDataset(*tensors.values())


def contrastive_loss(image, text, temperature):
    """让每个向量从其余图文向量中找回配对的另一模态"""
    n = len(image)
    features = F.normalize(torch.cat([image, text]), dim=1)
    logits = features @ features.T / temperature
    logits.fill_diagonal_(-torch.inf)
    # 前 n 行为图，后 n 行为文，正样本位置相差 n
    targets = (torch.arange(2 * n, device=image.device) + n) % (2 * n)
    return F.cross_entropy(logits, targets)


def training_loss(image_net, text_net, batch, alpha, temperature):
    """计算一批原样本和增强样本的 MSIH 损失"""
    image_heads, text_heads, image_feat, text_feat = batch
    # 四个张量共用同一组搭档和混合系数，保证增强后的图文仍然配对
    ratio = np.random.beta(1, 1)
    partners = torch.randperm(len(image_heads)).to(image_heads.device)
    mixed_image, mixed_text, mixed_image_feat, mixed_text_feat = (
        ratio * x + (1 - ratio) * x[partners] for x in batch
    )
    image_code, image_restore = image_net(image_heads, alpha, mixed_image)
    text_code, text_restore = text_net(text_heads, alpha, mixed_text)

    # 前半批重构原全局特征，后半批重构混合后的全局特征
    image_target = torch.cat([image_feat, mixed_image_feat])
    text_target = torch.cat([text_feat, mixed_text_feat])
    hash_loss = contrastive_loss(image_code, text_code, temperature)
    restore_loss = contrastive_loss(image_restore, text_restore, temperature)
    same = F.mse_loss(image_restore, image_target) + F.mse_loss(text_restore, text_target)
    cross = F.mse_loss(image_restore, text_target) + F.mse_loss(text_restore, image_target)

    # 降低软掩码的熵，让权重逐渐集中到部分头上
    entropy = 0
    for net in (image_net, text_net):
        weights = net.mask.softmax(dim=0)
        entropy -= (weights * torch.log(weights + 1e-10)).sum()
    return hash_loss + restore_loss + 10 * same + cross + 0.01 * entropy


def train():
    """先分别选头，再联合优化图像和文本分支"""
    clusters, ratio, temperature, epochs, interval = SETTINGS[DATASET]
    data = load_train_data()
    image_heads, text_heads, _, _ = data.tensors
    image_ids = select_heads(image_heads, clusters, ratio, DEVICE)
    text_ids = select_heads(text_heads, clusters, ratio, DEVICE)

    torch.manual_seed(2026)
    np.random.seed(2026)
    image_net = HashBranch(image_ids, BITS).to(DEVICE)
    text_net = HashBranch(text_ids, BITS).to(DEVICE)
    params = list(image_net.parameters()) + list(text_net.parameters())
    optimizer = torch.optim.Adam(params, lr=0.001, weight_decay=1e-5)
    loader = DataLoader(data, batch_size=BATCH_SIZE, shuffle=True)

    for epoch in range(1, epochs + 1):
        # 随轮次增大 tanh 的斜率，让连续码逐渐接近 ±1
        alpha = math.sqrt(epoch)
        total = 0
        for batch in loader:
            batch = [x.to(DEVICE) for x in batch]
            loss = training_loss(image_net, text_net, batch, alpha, temperature)
            if not torch.isfinite(loss):
                raise ValueError("损失出现 NaN 或无穷值")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch[0])

        if epoch == 1 or epoch % interval == 0:
            image_net.sparsify_mask()
            text_net.sparsify_mask()
        print(f"Epoch {epoch}/{epochs}  loss={total / len(data):.6f}")
    return image_net, text_net


if __name__ == "__main__":
    train()
