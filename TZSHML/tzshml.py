"""TZSHML 作者 MATLAB 实现的 NumPy/SciPy 移植。

以公开代码为对照，不静默改成论文中的另一套更新公式。
输入按样本为行。active_bits 是 top-r 的 r，真实维度为 r/sparsity。
"""
from dataclasses import dataclass, asdict
import json
import numpy as np
from scipy.linalg import orth, solve_sylvester
from scipy.spatial.distance import cdist

EPS = np.finfo(np.float64).eps


def pinv(a):
    # MATLAB 默认 SVD 截断阈值 max(size(A))*eps(norm(A)) 的相近实现。
    u, s, vh = np.linalg.svd(a, full_matrices=False)
    tol = max(a.shape) * np.spacing(s[0]) if len(s) else 0.
    inv = np.divide(1., s, out=np.zeros_like(s), where=s > tol)
    return (vh.T * inv) @ u.T


def rsign(x, active_bits):
    if not 1 <= active_bits <= x.shape[1]:
        raise ValueError("active_bits 必须介于 1 和实际码维度之间")
    if active_bits == x.shape[1]:
        return np.sign(x)  # 保留作者 sf=1 特殊分支；导出时固定 >0。
    order = np.argsort(-x, axis=1, kind="stable")[:, :active_bits]
    out = np.zeros(x.shape, dtype=np.float64)
    np.put_along_axis(out, order, 1., axis=1)
    return out


def recover_labels(observed, prediction, alpha3=1., alpha4=1.):
    """作者无约束二次目标的逐元素精确最小解，再按作者 >0.5 阈值离散化。"""
    known = (observed != -1).astype(float)
    relaxed = (alpha3 * known * observed + alpha4 * prediction) / (alpha3 * known + alpha4)
    return (relaxed > .5).astype(float), relaxed


def kmeans_labels(x, k, rng, max_iter=100):
    """k-means++ / Lloyd；空簇移入远离中心的单个样本，不改簇数。"""
    n = len(x)
    if not 1 <= k <= n:
        raise ValueError("簇数必须 <= 训练样本数")
    first = int(rng.integers(n))
    centers = [x[first].copy()]
    chosen = {first}
    for _ in range(1, k):
        d = cdist(x, np.asarray(centers), "sqeuclidean").min(1)
        if d.sum() > 0:
            idx = rng.choice(n, p=d/d.sum())
        else:
            idx = next(i for i in range(n) if i not in chosen)
        chosen.add(int(idx))
        centers.append(x[idx].copy())
    centers = np.asarray(centers)
    previous = None
    for _ in range(max_iter):
        distances = cdist(x, centers, "sqeuclidean")
        labels = distances.argmin(1)
        counts = np.bincount(labels, minlength=k)
        for empty in np.flatnonzero(counts == 0):
            eligible = counts[labels] > 1
            costs = np.where(eligible, distances[np.arange(n), labels], -np.inf)
            idx = int(costs.argmax())
            counts[labels[idx]] -= 1
            labels[idx] = empty
            counts[empty] = 1
        if previous is not None and np.array_equal(labels, previous):
            break
        previous = labels.copy()
        sums = np.zeros_like(centers)
        np.add.at(sums, labels, x)
        centers = sums / counts[:, None]
    return labels


def cluster_product(v, assignments, cluster_counts):
    """等价于 sum_j w_j L_j(L_j'V)，无需构造 n*n 相似矩阵。"""
    out = np.zeros_like(v)
    for lab, k in zip(assignments, cluster_counts):
        sums = np.zeros((k, v.shape[1]))
        np.add.at(sums, lab, v)
        out += (k / sum(cluster_counts)) * sums[lab]
    return out


@dataclass
class Parameters:
    active_bits: int = 2
    sparsity: float = .05
    iterations: int = 5
    hidden_dim: int = 400
    clusters: tuple = (50, 100, 200)
    alpha1: float = 1.
    alpha2: float = 1.
    alpha3: float = 1.
    alpha4: float = 1.
    alpha5: float = 1.
    alpha6: float = 1.
    alpha7: float = 1.
    alpha8: float = 1.
    alpha9: float = .1
    regularization: float = 1.
    theta: float = 1.
    seed: int = 2024

    @property
    def code_dimension(self):
        k = self.active_bits / self.sparsity
        if self.active_bits < 1 or not 0 < self.sparsity <= 1 or not np.isclose(k, round(k)):
            raise ValueError("active_bits/sparsity 必须是正整数，不能把非整数维度截断")
        return int(round(k))


class TZSHML:
    def __init__(self, parameters=None):
        self.parameters = parameters or Parameters()

    def _recover(self, x1, x2, labels, xm1, xm2, ym, rng):
        p = self.parameters
        c = labels.shape[1]
        x, y = x1.T, x2.T
        ll = (labels / np.sqrt(np.maximum(1e-14, (labels**2).sum(1)))[:, None]).T
        w1 = rng.random((p.hidden_dim, x.shape[0]))
        r1 = rng.random((c, p.hidden_dim))
        w2 = rng.random((p.hidden_dim, y.shape[0]))
        r2 = rng.random((c, p.hidden_dim))
        for _ in range(p.iterations):
            f1, f2 = r1 @ w1 @ x, r2 @ w2 @ y
            lhs = 2*p.alpha2*np.eye(c) + p.alpha1*(f1@f1.T + f2@f2.T)
            rhs = p.alpha2*(f1+f2) + p.alpha1*((f1@ll.T)@ll + (f2@ll.T)@ll)
            u = np.linalg.solve(lhs, rhs)
            m1 = np.diag(1/(2*np.sqrt(((r1@w1)**2).sum(1)+EPS)))
            m2 = np.diag(1/(2*np.sqrt(((r2@w2)**2).sum(1)+EPS)))
            # 两个 W 更新均使用旧 R；随后两个 R 更新使用新 W。
            def update_w(r, z, m):
                inv = pinv(p.alpha1*r.T@u@u.T@r + p.alpha2*r.T@r)
                wa = inv @ (p.regularization*r.T@m@r)
                wc = inv @ (p.alpha1*r.T@(u@ll.T)@(ll@z.T) + p.alpha2*r.T@u@z.T)
                return solve_sylvester(wa, z@z.T, wc)
            w1, w2 = update_w(r1, x, m1), update_w(r2, y, m2)
            def update_r(w, z, m):
                inv = pinv(p.alpha1*u@u.T + p.alpha2*np.eye(c))
                ww = pinv(w@w.T)
                ra = inv @ (p.regularization*m)
                rb = (w@z@z.T@w.T) @ ww
                rc = inv @ (p.alpha1*(u@ll.T)@(ll@z.T)@w.T + p.alpha2*u@z.T@w.T) @ ww
                return solve_sylvester(ra, rb, rc)
            r1, r2 = update_r(w1, x, m1), update_r(w2, y, m2)
        prediction = np.maximum(0., .5*xm1@w1.T@r1.T + .5*xm2@w2.T@r2.T)
        recovered, relaxed = recover_labels(ym, prediction, p.alpha3, p.alpha4)
        self.recovery_ = dict(W1=w1, R1=r1, W2=w2, R2=r2, prediction=prediction, relaxed=relaxed)
        return recovered

    def fit(self, image, text, labels, class_embeddings, missing_image=None,
            missing_text=None, missing_labels=None, initial=None, assignments=None):
        p = self.parameters
        rng = np.random.default_rng(p.seed)
        image, text, labels, attrs = [np.asarray(a, dtype=np.float64)
                                     for a in (image, text, labels, class_embeddings)]
        if not len(image) or len(image) != len(text) or len(image) != len(labels):
            raise ValueError("完整标签组的图文与标签行数必须一致且非空")
        if attrs.shape[0] != labels.shape[1] or not np.isin(labels, [0, 1]).all():
            raise ValueError("类别向量行数须对应标签列，完整标签组只能含 0/1")
        self.recovery_ = {}
        supplied = (missing_image is not None, missing_text is not None, missing_labels is not None)
        if any(supplied) and not all(supplied):
            raise ValueError("缺失组必须同时提供两模态与标签")
        if all(supplied) and len(missing_labels):
            m1, m2, ml = [np.asarray(a, dtype=np.float64)
                           for a in (missing_image, missing_text, missing_labels)]
            if len(m1) != len(m2) or len(m1) != len(ml) or ml.shape[1] != labels.shape[1]:
                raise ValueError("缺失组样本或标签维度不一致")
            if not np.isin(ml, [-1, 0, 1]).all():
                raise ValueError("缺失标签使用 -1，已知标签使用 0/1")
            rec = self._recover(image, text, labels, m1, m2, ml, rng)
            image, text, labels = np.vstack((image,m1)), np.vstack((text,m2)), np.vstack((labels,rec))
        self.labels_ = labels
        n, d1 = image.shape
        d2, k = text.shape[1], p.code_dimension
        if n < k:
            raise ValueError("训练样本数必须不少于码维度，以保持作者 orth 初始化")
        if not all(np.isfinite(a).all() for a in (image, text, labels, attrs)):
            raise ValueError("训练输入包含非有限值")
        self.embedding_ = (labels @ attrs) / (labels.sum(1, keepdims=True) + EPS)
        x, y, yn = image.T, text.T, labels.T
        e = self.embedding_
        if initial is None:
            # 作者代码先创建未使用的 Z；保留随机数消耗顺序的含义。
            rng.standard_normal((attrs.shape[1], attrs.shape[1]))
            v = np.sqrt(n*p.active_bits/k) * orth(rng.random((n,k)))
            state = dict(V=v, B=rsign(v,p.active_bits), W=rng.random((attrs.shape[1],k)),
                         P1=rng.random((d1,k)), P2=rng.random((d2,k)),
                         t1=np.ones((1,k)), t2=np.ones((1,k)))
        else:
            state = {key: np.array(value,dtype=np.float64,copy=True) for key,value in initial.items()}
        self.initial_ = {key:value.copy() for key,value in state.items()}
        self.assignments_ = ([kmeans_labels(labels, count, rng) for count in p.clusters]
                             if assignments is None else [np.asarray(a,dtype=int) for a in assignments])
        if len(self.assignments_) != len(p.clusters):
            raise ValueError("聚类分组数量与参数不一致")
        self.history_ = []
        invx = pinv((p.alpha8+p.alpha9)*x@x.T+p.regularization*np.eye(d1))
        invy = pinv((p.alpha8+p.alpha9)*y@y.T+p.regularization*np.eye(d2))
        inve = pinv(p.alpha5*e.T@e+p.regularization*np.eye(e.shape[1]))
        sx, sy = x.sum(1,keepdims=True), y.sum(1,keepdims=True)
        def similarity(v):
            return .5*yn.T@(yn@v) + .1*x.T@(x@v) + .1*y.T@(y@v) + .3*cluster_product(v,self.assignments_,p.clusters)
        for step in range(p.iterations):
            v,b,w,p1,p2,t1,t2 = [state[key] for key in ("V","B","W","P1","P2","t1","t2")]
            b = rsign(p.alpha7*v + p.alpha6*p.active_bits*similarity(v)
                      + p.theta*n*p.active_bits/k, p.active_bits)
            # 遵循公开源码：V 的分子未加 alpha7*B，也未采用论文的正交 SVD 更新。
            vnum = p.alpha5*e@w + p.alpha9*(image@p1+text@p2+t1+t2) + p.alpha6*p.active_bits*similarity(b)
            v = vnum @ pinv((p.alpha5+p.alpha7+p.alpha9)*np.eye(k)+p.alpha6*b.T@b)
            w = inve @ (p.alpha5*e.T@v)
            p1 = invx @ (p.alpha8*sx@t1+p.alpha8*x@(text@p2)-p.alpha8*sx@t2
                         +p.alpha9*x@v-p.alpha9*sx@t1)
            p2 = invy @ (p.alpha8*sy@t2+p.alpha8*y@(image@p1)-p.alpha8*sy@t1
                         +p.alpha9*y@v-p.alpha9*sy@t2)
            t1 = (p.alpha9*v-p.alpha9*image@p1+p.alpha8*image@p1-p.alpha8*text@p2+p.alpha8*t2).mean(0,keepdims=True)
            t2 = (p.alpha9*v-p.alpha9*text@p2+p.alpha8*text@p2-p.alpha8*image@p1+p.alpha8*t1).mean(0,keepdims=True)
            state = dict(V=v,B=b,W=w,P1=p1,P2=p2,t1=t1,t2=t2)
            if not all(np.isfinite(a).all() for a in state.values()):
                raise FloatingPointError(f"第 {step+1} 次更新出现非有限值")
            self.history_.append(dict(iteration=step+1, latent_norm=float(np.linalg.norm(v)),
                                      unique_training_codes=int(len(np.unique(b,axis=0)))))
        self.state_ = state
        return self

    def encode(self, features, modality):
        key = {"image":("P1","t1"), "text":("P2","t2")}[modality]
        # 与作者 demo 一致，用减漂移；保留与论文文字/部分训练式的符号差异。
        raw = np.asarray(features,dtype=float) @ self.state_[key[0]] - self.state_[key[1]]
        return (rsign(raw,self.parameters.active_bits)>0).astype(np.uint8)

    def save(self, path):
        np.savez_compressed(path, **self.state_, parameters=json.dumps(asdict(self.parameters)),
                            recovered_labels=self.labels_, history=json.dumps(self.history_))

    @classmethod
    def load(cls, path):
        with np.load(path,allow_pickle=False) as f:
            obj = cls(Parameters(**json.loads(str(f["parameters"]))))
            obj.state_ = {k:f[k] for k in ("V","B","W","P1","P2","t1","t2")}
            obj.labels_ = f["recovered_labels"]
            obj.history_ = json.loads(str(f["history"]))
        return obj
