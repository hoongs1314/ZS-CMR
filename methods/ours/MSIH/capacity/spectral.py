"""利用训练图文拟合分歧投影和已见去冗余码"""
import numpy as np
from scipy.linalg import eigh


def unit(x):
    """按行转换为单位向量"""
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-08)


def angular(a, b, n, width):
    """用本轮训练配对重建按分歧抑制的连续方向"""
    S = a[:n].T @ b[:n] / n
    S = (S + S.T) * 0.5
    eye = np.eye(len(S))
    diff = a[:n] - b[:n]
    D = diff.T @ diff / n
    B = D + np.trace(D) * eye / len(S)
    d, w = eigh(S, B, subset_by_index=[len(S) - width, len(S) - 1])
    assert d[0] > 0 and np.allclose(w.T @ B @ w, np.eye(width), atol=1e-08)
    return (unit(a @ w), unit(b @ w), w)


def binary(x):
    """用零点作统一符号阈值"""
    return np.where(x >= 0, 1.0, -1.0)


def center(x):
    """按训练列去均值"""
    return x - x.mean(0)


def rotate(Z, bits):
    """在规定的子空间内用正交迭代量化"""
    width = Z.shape[1]
    W = np.eye(width)
    if bits == width - 2:
        v = unit(Z.mean(0, keepdims=True))
        P = W - v.T @ v
        _, W = np.linalg.eigh(P @ (Z.T @ Z) @ P)
        W = W[:, -(width - 2):]
        assert np.allclose(v @ W, 0, atol=1e-09)
    X = Z @ W
    R = np.eye(bits)
    for _ in range(50):
        U, _, V = np.linalg.svd(X.T @ binary(X @ R))
        R = U @ V
    return W @ R


def quantize(f, p, u, W, C):
    """计算单位码中直接来自已见概率的分量及两种合并"""
    raw = f @ W
    h = unit(raw)
    k = f[:, 512:] @ W[512:] / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-08)
    assert np.allclose(h - k, f[:, :512] @ W[:512] / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-08))
    d = 0.65 * np.sqrt(p.max(1, keepdims=True)) * (1 - u[:, None]) * unit(p @ C)
    base = unit(k)
    pos = np.maximum(np.sum(base * d, 1, keepdims=True), 0)
    mag = np.linalg.norm(k, axis=1, keepdims=True)
    orth = d - pos * base
    corrected = orth + (np.hypot(pos, mag) - mag) * base
    # 同向部分的合成向量严格保持原两项能量之和
    mask = pos[:, 0] > 0
    assert np.allclose(np.sum((k + corrected)[mask] ** 2, 1), np.sum((k * k + d * d)[mask], 1))
    log = np.column_stack([mag, pos, np.linalg.norm(d, axis=1), np.linalg.norm(corrected, axis=1)])
    return h + corrected


def fit_prob(x, y):
    """利用训练组外预测，各维取三次中位数"""
    n = len(y)
    rng = np.random.default_rng(2026)
    models = []
    for d in rng.normal(size=(3, x.shape[1])):
        v = np.cumsum(x * d, axis=1)[:, -1]
        cut = np.quantile(v[:n], [0.2, 0.4, 0.6, 0.8])
        groups = np.searchsorted(cut, v, side='right')
        params = []
        p = np.zeros((len(x), y.shape[1]))
        for k in range(5):
            ref = np.flatnonzero(groups[:n] != k)
            dest = np.flatnonzero(groups == k)
            assert not np.intersect1d(dest, ref).size
            mu = x[ref].mean(0)
            avg = y[ref].mean(0)
            z = x[ref] - mu
            proj = np.linalg.solve(z.T @ z + np.eye(x.shape[1]), z.T @ (y[ref] - avg))
            params.append((mu, proj, avg))
            p[dest] = ((x[dest] - mu) @ proj + avg).clip(0, 1)
        models.append((d, cut, params))
    return models
