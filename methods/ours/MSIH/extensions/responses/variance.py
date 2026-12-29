"""训练阶段和独立部署共用的内容读出与尾位预测"""
import numpy as np
from . import answers, words, trust, perm


def begin(head):
    """记录当次按行固定的本模态输入"""
    if head.bits != 16 or head.pool is None:
        raise ValueError('该响应读出仅适用于 16 位双池')
    answers.start(head)
    head.trace = [[], []]
    head.cache = [[], []]
    head.spectral['full_g'] = [[], []]


def capture(head):
    """拆出本模态的逐行原始读数"""

    def array(saved):
        """按前向顺序合并各塔记录"""
        return np.stack([np.concatenate(k, 0) for k in saved])
    obs = answers.finish(head)
    assigned = array(head.cache)
    evidence = array(head.trace)
    projected = array(head.spectral.pop('full_g'))
    del head.cache, head.trace
    return dict(obs=obs, projected=projected, evidence=evidence, revised=assigned, permutation=head.perm.cpu().numpy(), orientation=head.sign.cpu().numpy())


def aligned(record, scale):
    """恢复当前档位的端点与可动坐标"""
    if not scale:
        return (np.arange(14), record['obs'][:, :, 1:15])
    m = (scale - 1) % 3
    pos = record['permutation'][m]
    keep = np.flatnonzero(pos != 13)
    assert len(keep) == 13
    x = record['revised'][:, :, pos[keep]] * record['orientation'][m, keep]
    if scale <= 3:
        x = x + record['projected'][:, :, keep]
    return (keep, x)


def combine(src, w, wide):
    """与原训练支持平均，0 档保留词宽度"""
    return src[:, 0] + src[:, 2] + (src[:, 3] if wide else 0) + w


def newtail(src, rank, k, q):
    """按单条是查询还是候选的外部输入接口设定末两位"""
    a, m = src[:, 6:8].T.astype(np.float32)
    high = rank >= np.where(q, 0.5, 0.82)
    mid = ~q & ~high & ((rank >= 0.65) | (m >= 0.5))
    prefer = src[:, 8] >= 0.5
    if k:
        prefer |= [a, (a + m) * 0.5, m][(k - 1) % 3] >= 0.5
    return np.column_stack([q | high | mid & prefer, high | mid & ~prefer]).astype(np.int8) * 2 - 1


def prepare(bank, rows, train, Y, record, query_count):
    """重建问间差分权重、行分组和覆盖标尺"""
    ix = np.argsort(rows)[np.searchsorted(np.sort(rows), train)]
    assert np.array_equal(rows[ix], train) and ix.min() >= query_count
    obs = record['obs']
    assert Y.shape[0] == len(train) and Y.sum(1).min() > 0
    cuts = np.stack([np.quantile(v, [0.2, 0.4, 0.6, 0.8]) for v in obs[:, ix, 0]])
    group = np.stack([np.searchsorted(c, v, 'right') for c, v in zip(cuts, obs[:, ix, 0])])
    state = dict(train=train.copy(), labels=Y.astype(int), cuts=cuts, group=group)
    state['kernels'] = []
    state['audit'] = {}
    state['mapper'] = []
    state.update(positions=ix, query_count=query_count)
    for j in (0, 1):
        g = np.searchsorted(state['cuts'][j], obs[j, :, 0], 'right')
        assert np.array_equal(g[ix], state['group'][j])
        vals, trace = words.vote(words.parts(bank.take(j, rows)), Y.astype(int), ix, g)
        w = vals[:, 0]
        src = record['evidence'][j]
        state['audit'].update({f'{j}_' + k: v for k, v in trace.items()})
        # 差量回归只取前三组统计，后六列对照组及其补零不参与推理
        assert np.all(trace['coef'][0, 9:] == 0)
        mapping = dict(coef=trace['coef'][0, :9], obs=trace['obs'][ix, :9], train_vote=w[ix], signal=[combine(src[ix], w[ix], wide) for wide in (False, True)])
        state['mapper'].append(mapping)
        kernels = []
        for h in range(5):
            hit = np.flatnonzero(g == h)
            tr = train[state['group'][j] != h]
            assert not np.intersect1d(rows[hit], tr).size
            mine = bank.take(j, rows[hit])
            ref = bank.take(1 - j, tr)
            kernels.append(sum(((a @ b.T).toarray() for a, b in zip(mine, ref))) * 0.5)
        state['kernels'].append(kernels)
    return state


def predict_word(bank, state, j, rows, obs):
    """仅用声明过的许可参考与当前输入逐行计算组外预测"""
    mapping = state['mapper'][j]
    g = np.searchsorted(state['cuts'][j], obs[:, 0], 'right')
    out = np.zeros(len(rows))
    refgroup = state['group'][j]
    for h in range(5):
        hit = np.flatnonzero(g == h)
        if not len(hit):
            continue
        tr = state['train'][refgroup != h]
        assert not np.intersect1d(rows[hit], tr).size
        a = words.parts(bank.take(j, np.r_[tr, rows[hit]]))
        raw = np.column_stack([words.features(x, np.arange(len(tr)), np.arange(len(tr), len(tr) + len(hit))) for x in a[:3]])
        y = mapping['obs'][refgroup == h]
        fn = lambda x: (words.ranks(y, x) - 0.5) @ mapping['coef']
        out[hit] = words.ranks(fn(y), fn(raw))
    return out


def support(bank, state, j, rows, obs, base, x, mode, existing=None):
    """从单端回答和固定训练符号计算每个候选的二阶风险"""
    u = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    g = np.searchsorted(state['cuts'][j], obs[:, 0], 'right')
    z = np.zeros_like(u)
    v = np.zeros_like(u)
    d = u.shape[1]
    mats = np.zeros((5, d, d))
    cov = np.zeros((len(rows), d, d))
    for h in range(5):
        ix = np.flatnonzero(g == h)
        use = state['group'][j] != h
        tr = state['train'][use]
        assert not np.intersect1d(rows[ix], tr).size
        Y = state['labels'][use]
        B = base[1 - j, use].astype(float)
        key = np.unique(Y, axis=0, return_inverse=True)[1].ravel()
        if existing is None:
            other = bank.take(1 - j, tr)
        for a in range(0, len(ix), 320):
            hit = ix[a:a + 320]
            if existing is None:
                K = sum(((s @ t.T).toarray() for s, t in zip(bank.take(j, rows[hit]), other))) * 0.5
            else:
                K = existing[h][a:a + len(hit)]
            val, mats[h] = trust.project(u[hit], K, B, key, np.ones((1, len(hit))))
            z[hit] = val[0]
            v[hit] = trust.targets(B, Y, obs[hit, 15:])
            cov[hit] = perm.scales(u[hit], K, B, key)[0]
    return (g, z, v, mats, cov)


def choices(b, x, r):
    """计算可行符号集合与加一倍条件标准差的总代价"""
    g, z, v, m, cov = r
    loc, start, c, gain, loss = trust.states(b, x, g, z, v, m, np.ones(len(b)))
    change = (c - b[loc]) / np.sqrt(c.shape[1])
    var = np.einsum('ij,ijk,ik->i', change, cov[loc], change)
    assert var.min() > -1e-10
    return (loc, start, c, gain, loss + np.sqrt(np.maximum(var, 0.0)))


def decide(data, price):
    """以已拟合的已见约束选择本端符号"""
    loc, start, c, gain, loss = data
    sel = answers.plan(loc, start, np.arange(len(c)), loss - price * gain)
    return (c[sel], gain[sel])


def train(bank, state, rows, k, record, base):
    """固定当前编码得到本次训练状态和双向评价用码"""
    keep, X = aligned(record, k)
    ix = state['positions']
    pack = {name: state[name] for name in ('train', 'labels', 'cuts', 'group', 'mapper')}
    pack.update(keep=keep, base=base[:, ix], hashes=bank.hashes, price=[], scale=k)
    B = base[:, ix][:, :, keep]
    out = base.copy()
    log = {}
    for j in (0, 1):
        obs = record['obs'][j]
        x = X[j]
        b = base[j][:, keep].astype(float)
        if k:
            assert np.array_equal(x >= 0, b > 0)
        r = support(bank, state, j, rows, obs, B, x, k, state['kernels'][j])
        g, z, v, m, cov = r
        assert np.array_equal(g[ix], state['group'][j])
        price = answers.price(*choices(b[ix], x[ix], (g[ix], z[ix], v[ix], m, cov[ix])))[0]
        pack['price'].append(price)
        c, gain = decide(choices(b, x, r), price)
        assert gain[ix].sum() >= -1e-10
        out[j][:, keep] = c
        src = record['evidence'][j]
        w = state['audit'][f'{j}_vote'][:, 0]
        rank = words.ranks(pack['mapper'][j]['signal'][int(k == 0)], combine(src, w, k == 0))
        out[j, :, 14:] = newtail(src, rank, k, np.arange(len(rows)) < state['query_count'])
        log.update({f'{j}_price': price, f'{j}_gain': gain[ix].sum(), f'{j}_changed': int(np.sum(c != b)), f'{j}_tail': int(np.sum(out[j, :, 14:] != base[j, :, 14:]))})
    pack['expected'] = out[:, ix]
    assert np.isin(out, [-1, 1]).all()
    return (out, pack, log)


def apply(bank, state, j, rows, obs, x, src, b, query):
    """独立编码本模态，不更新任何训练标尺"""
    assert state['hashes'] == bank.hashes
    k, keep = (state['scale'], state['keep'])
    out = b.copy()
    if k:
        assert np.array_equal(x >= 0, b[:, keep] > 0)
    B = state['base'][:, :, keep]
    w = predict_word(bank, state, j, rows, obs)
    rank = words.ranks(state['mapper'][j]['signal'][int(k == 0)], combine(src, w, k == 0))
    out[:, 14:] = newtail(src, rank, k, np.full(len(rows), query, bool))
    for a in range(0, len(rows), 2048):
        sl = slice(a, a + 2048)
        r = support(bank, state, j, rows[sl], obs[sl], B, x[sl], k)
        original = b[sl][:, keep].astype(float)
        out[sl][:, keep] = decide(choices(original, x[sl], r), state['price'][j])[0]
    return out
