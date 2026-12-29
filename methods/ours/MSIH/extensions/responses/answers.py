"""按可见组合内的问答距离校正 14 个内容位"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import softmax


def distribution(x, lens):
    """在每个问题内归一概率，若有多条原文先分别处理再等权合并"""
    assert x.shape == (lens.sum(), 257)
    ids = x[:, :128].astype(int)
    assert np.array_equal(ids, x[:, :128]) and ids.min() >= 0 and (ids.max() < 151936)
    assert np.diff(np.sort(ids, axis=1), axis=1).min() > 0
    p = softmax(x[:, 128:256].astype(float) * 0.5, axis=1)
    assert np.all(lens > 0)
    p /= np.repeat(lens, lens)[:, None]
    out = csr_matrix((p.ravel(), ids.ravel(), np.r_[0, np.cumsum(lens) * 128]), shape=(len(lens), 151936))
    out.sum_duplicates()
    assert np.allclose(out.sum(1).A1, 1.0)
    return out.sqrt()


class ResponseBank:
    """由调用方提供行号、四个有序稀疏响应矩阵和输入签名。"""

    def __init__(self, rows, tables, hashes):
        """只建立行号映射，不从输入池拟合语义统计。"""
        rows = np.asarray(rows)
        if rows.ndim != 1 or len(np.unique(rows)) != len(rows):
            raise ValueError('响应行号无效')
        if len(tables) != 4 or not hashes or any((t.shape[0] != len(rows) for t in tables)):
            raise ValueError('需要对齐的图像两问、文本两问及来源签名')
        self.order = np.argsort(rows)
        self.ids = rows[self.order]
        self.tables = tables
        self.hashes = hashes

    def take(self, side, rows):
        """只向一端提供本模态的两问"""
        a = np.searchsorted(self.ids, rows)
        assert np.array_equal(self.ids[a], rows)
        return [self.tables[side * 2 + k][self.order[a]] for k in (0, 1)]


def start(head):
    """为已锁定的新分支记录单模态内部张量"""
    head.spectral['answer'] = [[], []]


def finish(head):
    """分别合并两个单模态的读数，第一维是单行投影分组值"""
    saved = head.spectral.pop('answer')
    return np.stack([np.concatenate(v, axis=0) for v in saved])


def observation(x, moved, p):
    """返回分组投影、14 维实际读出与组外已见概率"""
    unit = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    key = np.round(unit @ np.random.default_rng(2026).normal(size=512), 10)
    return np.column_stack([key, moved, p])


def demean(x, k):
    """减去组外参考内部同标签组合均值"""
    n = np.bincount(k)
    sums = np.zeros((len(n), x.shape[1]))
    np.add.at(sums, k, x)
    return x - (sums / n[:, None])[k]


def references(rows, labels, base, obs):
    """仅以许可训练记录定义异塔投影目标和分组边界"""
    assert obs.shape == (2, len(rows), 15 + labels.shape[1])
    assert np.isfinite(obs).all() and labels.sum(1).min() > 0
    assert base.shape == (2, len(rows), 16) and np.isin(base, [-1, 1]).all()
    cuts = np.stack([np.quantile(q, [0.2, 0.4, 0.6, 0.8]) for q in obs[:, :, 0]])
    group = np.stack([np.searchsorted(c, q, 'right') for c, q in zip(cuts, obs[:, :, 0])])
    return dict(train=rows.copy(), labels=labels.astype(int), base=base.copy(), cuts=cuts, group=group)


def projection(u, K, Z, k):
    """用 14 维正则方程作校正，无组内变化或无支持则原样输出"""
    R = demean(Z / np.sqrt(14), k)
    M = R.T @ R
    lam = np.trace(M) / 14
    if lam <= 1e-20:
        return (u.copy(), np.eye(14))
    A = M + np.eye(14) * lam
    tgt = demean(K.T, k).T
    den = np.linalg.norm(tgt, axis=1)
    weight = np.linalg.norm(u @ R.T, axis=1) / np.maximum(den, 1e-12)
    rhs = tgt @ R * weight[:, None] + lam * u
    z = np.linalg.solve(A, rhs.T).T
    assert np.max(abs(z @ A - rhs)) < 1e-08
    z[den < 1e-12] = u[den < 1e-12]
    return (z, A / lam)


def covector(p, Z, Y):
    """按标签组合计算经验协方差方向"""
    group, k, n = np.unique(Y, axis=0, return_inverse=True, return_counts=True)
    sums = np.zeros((len(group), 14))
    np.add.at(sums, k.ravel(), Z)
    delta = sums - n[:, None] * Z.mean(0)
    H = np.column_stack([1 - (1 - p[:, idx > 0]).prod(1) for idx in group])
    v = H @ delta / len(Y)
    for i in [0, len(p) - 1]:
        w = 1 - (1 - p[i] * Y).prod(1)
        assert np.allclose(v[i], (w - w.mean()) @ Z / len(Y))
    return v


def read(bank, state, j, rows, obs):
    """用单端回答与已固定的异塔训练符号求解"""
    key = obs[:, 0]
    X = obs[:, 1:15]
    p = obs[:, 15:]
    assert np.max(p) <= 1 and np.min(p) >= 0
    u = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    g = np.searchsorted(state['cuts'][j], key, side='right')
    z = np.zeros_like(u)
    v = np.zeros_like(u)
    mats = np.zeros((5, 14, 14))
    for h in range(5):
        ix = np.flatnonzero(g == h)
        if not len(ix):
            continue
        use = state['group'][j] != h
        tr = state['train'][use]
        assert not np.intersect1d(rows[ix], tr).size
        Y = state['labels'][use]
        Z = state['base'][1 - j, use, :14].astype(float)
        keys = np.unique(Y, axis=0, return_inverse=True)[1].ravel()
        other = bank.take(1 - j, tr)
        for k in range(0, len(ix), 384):
            hit = ix[k:k + 384]
            mine = bank.take(j, rows[hit])
            K = sum(((a @ b.T).toarray() for a, b in zip(mine, other))) * 0.5
            z[hit], mats[h] = projection(u[hit], K, Z, keys)
            v[hit] = covector(p[hit], Z, Y)
    assert np.all(np.isfinite(z)) and np.all(np.isfinite(v))
    return (g, z, v, mats)


def states(b, a, V, z, covs, g):
    """把每行从原码出发的子集展开为可行组合"""
    num = (b != a).sum(1)
    offsets = np.r_[0, np.cumsum(1 << num)]
    loc = np.repeat(np.arange(len(b)), 1 << num)
    idx = np.arange(len(loc)) - offsets[loc]
    bit = (b != a).cumsum(1) - 1
    bit = np.maximum(bit, 0)
    select = (idx[:, None] >> bit[loc] & 1).astype(bool) & (a[loc] != b[loc])
    C = np.where(select, a[loc], b[loc])
    assert np.array_equal(C[offsets[1:] - 1], a) and np.array_equal(C[offsets[:-1]], b)
    gain = np.einsum('ij,ij->i', C - b[loc], V[loc])
    step = C / np.sqrt(14) - z[loc]
    cost = np.zeros(len(step))
    for r in range(5):
        sel = g[loc] == r
        diff = step[sel]
        cost[sel] = np.einsum('ij,ij->i', diff @ covs[r], diff)
    return (loc, offsets[:-1], C, gain, cost)


def plan(loc, start, ids, value):
    """分组取每行目标最小且枚举序号最小的组合"""
    smallest = np.minimum.reduceat(value, start)
    return np.minimum.reduceat(np.where(value == smallest[loc], ids, len(ids)), start)


def price(loc, start, codes, gain, cost):
    """只在本塔当前许可训练集上求最小可行乘子"""
    ids = np.arange(len(loc))

    def realized(lam):
        """计算共享乘子下整塔的已见间隔改变量"""
        pick = plan(loc, start, ids, cost - lam * gain)
        return np.cumsum(gain[pick])[-1]
    lo = hi = 0.0
    if realized(0.0) < 0:
        hi = 1.0
        while hi < 2 ** 64 and realized(hi) < 0:
            hi *= 2
        assert realized(hi) >= 0
        for _ in range(20):
            mid = 0.5 * (hi + lo)
            if realized(mid) < 0:
                lo = mid
            else:
                hi = mid
    return np.array([hi])


def space(b, obs, g, z, v, mats):
    """保留原来相对于空间端点真实翻转的坐标"""
    orig = b[:, :14].astype(float)
    guard = (obs[:, 1:15] >= 0) != (orig >= 0)
    a = np.where(guard, orig, np.where(z >= 0, 1.0, -1.0))
    return states(orig, a, v, z, mats, g)


def calibrate(state, j, obs, readout):
    """只在许可训练行确定整塔已见约束乘子"""
    assert len(obs) == len(state['train'])
    g, z, v, mats = readout
    assert np.array_equal(g, state['group'][j])
    vectors = space(state['base'][j], obs, g, z, v, mats)
    lam = price(*vectors)[0]
    loc, ptr, C, gain, cost = vectors
    selected = plan(loc, ptr, np.arange(len(loc)), cost - lam * gain)
    assert gain[selected].sum() >= -1e-10
    return lam


def transform(b, obs, readout, lam, modes):
    """对每条输入独立求解两个已经通过的受限符号码"""
    g, z, v, mats = readout
    out = {k: b.copy() for k in modes}
    for start in range(0, len(b), 2048):
        sl = slice(start, start + 2048)
        loc, ptr, C, gain, cost = space(b[sl], obs[sl], g[sl], z[sl], v[sl], mats)
        for k in out:
            assert k in (10, 11)
            if k == 11:
                loss = cost - lam * gain
            else:
                delta = C - b[sl, :14][loc]
                loss = np.where(gain >= -1e-12, -np.einsum('ij,ij->i', delta, z[sl][loc]), np.inf)
            idx = plan(loc, ptr, np.arange(len(loc)), loss)
            out[k][sl, :14] = C[idx]
            if k == 10:
                assert gain[idx].min() >= -1e-12
    return out


def fit(bank, train, Y, obs, base, mode):
    """在正式 5000 条训练输入上创建新的读出状态"""
    state = references(train, Y, base, obs)
    state['original'] = obs
    state['hashes'] = bank.hashes
    state['mode'] = mode
    state['price'] = np.zeros(2)
    for j in (0, 1):
        obsj = obs[j]
        r = read(bank, state, j, train, obsj)
        if mode == 11:
            state['price'][j] = calibrate(state, j, obsj, r)
        state['test' + str(j)] = transform(base[j], obsj, r, state['price'][j], (mode,))[mode]
    return state


def apply(bank, state, j, rows, obs, base):
    """按单塔的本行观察和训练参考恢复实际十六位"""
    assert bank.hashes == state['hashes']
    mode = state['mode']
    r = read(bank, state, j, rows, obs)
    return transform(base, obs, r, state['price'][j], (mode,))[mode]
