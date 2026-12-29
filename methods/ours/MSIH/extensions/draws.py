"""逐塔的联合首词、图像局部词和原文可观察词"""
import numpy as np
from scipy.special import softmax
from .conditional import marginal, solve, teacher
from ..capacity.spectral import unit


def joint(vectors, lex):
    """用本塔两套全局响应求共同第一词及两套预测的重合量"""
    s0, s1 = [100 * (f @ w.T) for f, w in zip(vectors, lex)]
    a, b = (softmax(s0, 1), softmax(s1, 1))
    g = 0.5 * (s0 + s1)
    return (g, softmax(g, 1), np.sqrt(a * b).sum(1, keepdims=True), a, b)


def calibrate(vectors, lex, run):
    """只对本阶段训练图像的对半组拟合条件词分布"""
    peak, group = run.pop('_image')
    G, p, _, _, _ = joint(vectors, lex)
    P = np.log(peak.astype(float)) * 100 / 60
    member = run['member']
    freq = run['freq']
    prior = np.log(freq / freq.sum())
    K = max(2, int(np.median(member.sum(1))))
    x = np.stack([G, P, np.broadcast_to(prior, G.shape)])
    models = []
    for j in [0, 1]:
        ref = (group != j) & (member.sum(1) >= 2)
        assert ref.sum() > 20
        c, it, grad = solve(np.ascontiguousarray(x[:, ref]), p[ref], teacher(p[ref], member[ref]))
        assert np.isfinite(c).all() and np.isfinite(grad)
        models.append([*c[:3], it, grad, int(ref.sum())])
    models = np.stack(models)
    run.update(k0=K, calibrator=models, groups=group)
    return (dict(slope=models[:, :3].copy(), prior=prior, K=K, words=run['words']), (peak, group))


def picture(G, p, state, local):
    """将视觉与配文的次词分别去首词后求边际分布"""
    peak, group = local
    P = np.log(peak.astype(float)) * 100 / 60
    a, b, c = state['slope'][group].T
    v = softmax(0.5 * (G + P), 1)
    q = softmax(a[:, None] * G + b[:, None] * P + c[:, None] * state['prior'], 1)
    ma = marginal(p, v)[0]
    mb = marginal(p, q)[0]
    return (p + ma + (mb - ma) / state['K']) * 0.5


def literal(p, mask):
    """求第二轮均匀从本行实词里排除第一词后的精确边际"""
    n = mask.sum(1, keepdims=True)
    extra = teacher(p, mask) if n.min() >= 2 else None
    if extra is None:
        extra = marginal(p, p)[0]
        keep = n[:, 0] >= 2
        if keep.any():
            extra[keep] = teacher(p[keep], mask[keep])
    return (p + extra) * 0.5


def sampled(vectors, lex, table, r, state, i, local):
    """两塔各自从单模态获得第二词，限制总作用量"""
    G, p, m, a, b = joint(vectors, lex)
    if i == 0:
        vote = picture(G, p, state, local)
        assert vote.max() <= 0.5000001 and np.allclose(vote.sum(1), 1)
    else:
        mask = np.array([[w in text for w in state['words']] for text in local], bool)
        vote = np.sqrt(literal(a, mask) * literal(b, mask))
        vote /= vote.sum(1, keepdims=True)
    return r[:, None] * unit(vote * m @ table) * m
