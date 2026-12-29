"""调整组外两问距离相对于当前连续坐标的权重"""
import numpy as np
from . import answers


def targets(B, Y, p):
    """在实际可变的坐标上求组外预测已见间隔"""
    sets, k, n = np.unique(Y, axis=0, return_inverse=True, return_counts=True)
    sums = np.zeros((len(sets), B.shape[1]))
    np.add.at(sums, k.ravel(), B)
    likelihood = np.column_stack([1 - (1 - p[:, z > 0]).prod(1) for z in sets])
    return likelihood @ (sums - n[:, None] * B.mean(0)) / len(Y)


def project(u, K, B, k, weights):
    """以同一 Gram 特征分解计算所有不同权重的显式解"""
    d = B.shape[1]
    R = answers.demean(B / np.sqrt(d), k)
    M = R.T @ R
    lam = np.trace(M) / d
    assert lam > 1e-15
    mat = M / lam
    T = answers.demean(K.T, k).T
    den = np.linalg.norm(T, axis=1)
    b = T @ R * (np.linalg.norm(u @ R.T, axis=1) / np.maximum(den, 1e-12) / lam)[:, None]
    eig, O = np.linalg.eigh(mat)
    z = []
    for w in weights:
        rhs = b * w[:, None] + u
        val = rhs @ O / (eig * w[:, None] + 1) @ O.T
        assert np.max(abs(val + w[:, None] * (val @ mat) - rhs)) < 1e-09
        val[den < 1e-12] = u[den < 1e-12]
        z.append(val)
    return (np.stack(z), mat)


def states(b, x, g, z, v, mats, w):
    """枚举以当前符号码为中心的所有许可子集"""
    d = b.shape[1]
    change = ((b > 0) == (x >= 0)) & ((z >= 0) != (b > 0))
    count = change.sum(1)
    start = np.r_[0, np.cumsum(1 << count)]
    loc = np.repeat(np.arange(len(b)), 1 << count)
    idx = np.arange(len(loc)) - start[loc]
    bit = np.maximum(change.cumsum(1) - 1, 0)
    select = (idx[:, None] >> bit[loc] & 1).astype(bool) & change[loc]
    c = np.where(select, -b[loc], b[loc])
    assert np.all(c[start[:-1]] == b)
    G = np.einsum('ij,ij->i', c - b[loc], v[loc])
    dev = c / np.sqrt(d) - z[loc]
    loss = (dev ** 2).sum(1)
    for h in range(5):
        sel = g[loc] == h
        loss[sel] += w[loc[sel]] * np.einsum('ij,ij->i', dev[sel] @ mats[h], dev[sel])
    return (loc, start[:-1], c, G, loss)
