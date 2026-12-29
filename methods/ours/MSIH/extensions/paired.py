"""PairedCue16 的两次不放回读出，不依赖局部特征。"""
import numpy as np
from ..capacity.spectral import unit


def inclusion(p):
    """精确求不放回两次后随机一名入选者的词分布"""
    j = p.argmax(1)
    ix = np.arange(len(p))
    best = p[ix, j]
    other = p.copy()
    other[ix, j] = 0
    rest = other.sum(1)
    assert (rest > 0).all()
    # 最大项单独计算，避免 1 减几乎为 1 的值
    odds = other / (1 - other)
    second = p * (odds.sum(1, keepdims=True) - odds) + other * (best / rest)[:, None]
    result = 0.5 * (p + second)
    assert np.allclose(result.sum(1), 1) and result.max() < 0.50000001
    return result


def sampled(vectors, lex, table, r):
    """用两种骨干各自的入选概率计算词方向"""
    probs = []
    for x, w in zip(vectors, lex):
        scores = x @ w.T
        values = np.exp(100 * (scores - scores.max(1, keepdims=True)))
        probs.append(values / values.sum(1, keepdims=True))
    mass = np.sqrt(probs[0] * probs[1]).sum(1, keepdims=True)
    vote = np.sqrt(inclusion(probs[0]) * inclusion(probs[1]))
    vote *= mass / vote.sum(1, keepdims=True)
    return r[:, None] * unit(vote @ table) * vote.sum(1, keepdims=True)
