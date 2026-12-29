"""从本折许可训练图文生成词方向与两塔各自的已见补偿"""
from collections import Counter
import numpy as np
from scipy.special import expit
from ..capacity.spectral import unit, center
from .draws import calibrate, sampled


def vocabulary(tokens):
    """只使用当前阶段训练行的原文词集，返回对齐词向量所需顺序。"""
    counts = Counter((w for tag in tokens for w in tag))
    words = sorted(counts, key=lambda w: (-counts[w], w))[:1024]
    member = np.array([[w in tag for w in words] for tag in tokens], bool)
    freq = np.array([counts[w] for w in words])
    assert np.array_equal(member.sum(0), freq)
    return dict(words=words, member=member, freq=freq, _tokens=tokens)


def evidence(vectors, lex):
    """标准化训练响应并为每个词保留前五十个证据"""
    sim = sum((x @ w.T for x, w in zip(vectors, lex))) * 0.5
    z = (sim - sim.mean(0)) / np.maximum(sim.std(0), 0.005)
    ix = np.argsort(-z, axis=0, kind='stable')[:50]
    out = np.zeros_like(sim)
    np.put_along_axis(out, ix, expit(np.take_along_axis(z, ix, 0) / 3), axis=0)
    return out


def residual(vectors, lex, table, r):
    """以同塔两种词预测的重叠程度限制另一语义的作用"""
    probs = []
    for x, w in zip(vectors, lex):
        scores = x @ w.T
        value = np.exp(100 * (scores - scores.max(1, keepdims=True)))
        probs.append(value / value.sum(1, keepdims=True))
    common = np.sqrt(probs[0] * probs[1])
    return r[:, None] * (unit(common @ table) * common.sum(1, keepdims=True))


def axis(p, C, r):
    """按已见预测强度分配同塔补偿"""
    c = unit(p @ C)
    return (c, np.sqrt(p.max(1, keepdims=True)) * (1 - r[:, None]) * c)


def protect(h, d, c, v):
    """只用训练行估计平均余弦不降低的最小补偿"""

    def cos(u):
        """计算各行的已见方向余弦"""
        return (unit(u) * c).sum(1)
    initial = cos(h)
    target = initial.mean()
    lo, hi = (0.0, 1.0)
    if cos(h + d).mean() >= target:
        hi = 0.0
    else:
        while cos(h + d + hi * v).mean() < target and hi < 64:
            hi *= 2
        assert cos(h + d + hi * v).mean() >= target
        for _ in range(45):
            middle = 0.5 * (lo + hi)
            if cos(h + d + middle * v).mean() < target:
                lo = middle
            else:
                hi = middle
    return (hi, np.stack([initial, cos(h + d), cos(h + d + hi * v)]))


def word_table(y, pairs, cal, lex):
    """把同已见标签组合内的内容差异汇总成词方向"""
    support = sum((evidence(pair, lex) for pair in pairs))
    ix = np.argsort(-support, axis=0, kind='stable')[:50]
    weights = np.take_along_axis(support, ix, axis=0)
    weights /= weights.sum(axis=0)
    h = center(unit(unit(cal[0][0]) + unit(cal[1][0])))
    group = np.unique(y, axis=0, return_inverse=True)[1].ravel()
    # 两个标志位不进入内容向量，分组累加宽度与当前投影输出一致。
    sums = np.zeros((group.max() + 1, h.shape[1]))
    np.add.at(sums, group, h)
    adj = h - (sums / np.bincount(group)[:, None])[group]
    table = unit(np.einsum('ji,jik->ik', weights, adj[ix]))
    return ix, weights, h, adj, table


def prepare_global(y, pairs, probs, C, cal, word, *, paired=False):
    """只用全局特征建立词表方向及已见补偿，供 WordBudget16 和 PairedCue16 复用。"""
    from .paired import sampled as sample_pair

    lex, run = word
    ix, weights, h, _, table = word_table(y, pairs, cal, lex)
    gains, proof = [], []
    for pair, p, (base, r, _) in zip(pairs, probs, cal):
        d = sample_pair(pair, lex, table, r) if paired else residual(pair, lex, table, r)
        c, v = axis(p, C, r)
        gain, trace = protect(base, d, c, v)
        gains.append(gain)
        proof.append(trace)
    run.update(top=ix, weights=weights, raw=h, table=table, gains=gains, proof=proof)
    return dict(lex=lex, table=table, gains=gains, paired=paired)


def apply_global(state, i, p, C, h, r, x, l, need_word):
    """分别返回全局词方向、已见补偿及对应的连续读出。"""
    from .paired import sampled as sample_pair

    _, v = axis(p, C, r)
    compensation = state['gains'][i] * v
    shifted = h + compensation
    full = d = None
    if need_word:
        predict = sample_pair if state["paired"] else residual
        d = predict([unit(x), unit(l)], state['lex'], state['table'], r)
        full = h + d + compensation
    return full, shifted, d, compensation


def prepare(y, pairs, probs, C, cal, word):
    """沿用全局词表并从许可的局部特征拟合第二个方向。"""
    lex, run = word
    ix, weights, h, adj, table = word_table(y, pairs, cal, lex)
    context, img = calibrate(pairs[0], lex, run)
    # 共享局部建表只替换第二次辅助，不改变原单词补偿和其他端点
    global_image = sum((a @ b.T for a, b in zip(pairs[0], lex))) * 0.5
    patch = np.log(img[0].astype(float)) / 60
    sim = (global_image + patch) * 0.5
    z = (sim - sim.mean(0)) / np.maximum(sim.std(0), 0.005)
    pos = np.argsort(-z, axis=0, kind='stable')[:50]
    score = evidence(pairs[1], lex)
    np.put_along_axis(score, pos, np.take_along_axis(score, pos, 0) + expit(np.take_along_axis(z, pos, 0) / 3), axis=0)
    top = np.argsort(-score, axis=0, kind='stable')[:50]
    val = np.take_along_axis(score, top, 0)
    val /= val.sum(axis=0)
    table2 = unit(np.einsum('ji,jik->ik', val, adj[top]))
    run.update(local_top=top, local_weight=val, local_table=table2)
    training_tokens = run.pop('_tokens')
    proof = []
    gains = []
    paired_gains = []
    paired_proof = []
    for pair, p, (base, r, _) in zip(pairs, probs, cal):
        d = residual(pair, lex, table, r)
        c, v = axis(p, C, r)
        gain, trace = protect(base, d, c, v)
        gains.append(gain)
        proof.append(trace)
        j = len(paired_gains)
        second = sampled(pair, lex, table2, r, context, j, img if j == 0 else training_tokens)
        gain2, trace2 = protect(base, second, c, v)
        paired_gains.append(gain2)
        paired_proof.append(trace2)
    run.update(top=ix, weights=weights, raw=h, table=table, gains=gains, proof=proof, paired_gains=paired_gains, paired_proof=paired_proof)
    return dict(lex=lex, table=table, table2=table2, context=context, gains=gains, paired_gains=paired_gains)


def apply(state, i, p, C, h, r, x, l, need_word, local):
    """将只保留补偿和同时加入词方向的内容分开提供"""
    c, v = axis(p, C, r)
    compensation = state['gains'][i] * v
    shifted = h + compensation
    full = first = second = d = None
    if need_word:
        ins = [unit(x), unit(l)]
        d = residual(ins, state['lex'], state['table'], r)
        first = d + compensation
        second = sampled(ins, state['lex'], state['table2'], r, state['context'], i, local) + state['paired_gains'][i] * v
        full = h + second
    return (full, shifted, d, compensation, first, second)
