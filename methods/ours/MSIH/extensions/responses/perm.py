"""按训练标签组合内的置换二阶矩控制候选改动"""
import numpy as np
from . import answers


def scales(u, K, B, k):
    """计算内积方向在保持各背景边缘分布时的协方差"""
    d = B.shape[1]
    R = answers.demean(B / np.sqrt(d), k)
    lam = np.trace(R.T @ R) / d
    T = answers.demean(K.T, k).T
    T *= (np.linalg.norm(u @ R.T, axis=1) / np.maximum(np.linalg.norm(T, axis=1), 1e-12))[:, None]
    n = np.bincount(k)
    gram = np.zeros((len(n), d * d))
    np.add.at(gram, k, (R[:, :, None] * R[:, None, :]).reshape(len(k), -1))
    gram /= np.maximum(n - 1, 1)[:, None]
    idx = np.argsort(k, kind='stable')
    mass = np.add.reduceat(np.square(T[:, idx]), np.r_[0, n.cumsum()[:-1]], axis=1)
    cond = (mass @ gram).reshape(-1, d, d)
    glob = (T * T).sum(1)[:, None, None] * (R.T @ R) / (len(R) - 1)
    # 以一条行上的任意方向独立检查完整协方差的作用
    delta = np.sin(np.arange(d) + 1)
    if len(T) and len(T) < 4:
        proj = R @ delta
        check = sum((np.dot(T[0, k == h], T[0, k == h]) * np.dot(proj[k == h], proj[k == h]) / (n0 - 1) for h, n0 in enumerate(n) if n0 > 1))
        assert abs(delta @ cond[0] @ delta - check) < 1e-08
    return np.stack([cond, glob]) * (4 / lam ** 2)
