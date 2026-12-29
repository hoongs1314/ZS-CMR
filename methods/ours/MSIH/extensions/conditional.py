"""根据训练文本和单塔预测拟合条件次词分布。"""
import numpy as np
from scipy.special import softmax
from scipy.optimize import minimize


def teacher(p, mask):
    """对第一轮分布边际化真实记录词中的第二轮采样"""
    n = mask.sum(1, keepdims=True)
    assert n.min() >= 2
    mass = (p * mask).sum(1, keepdims=True)
    return mask * ((p * ~mask).sum(1, keepdims=True) / n + np.maximum(mass - p, 0) / (n - 1))


def marginal(p, q):
    """单独拆出 q 最大项，避免接近单点分布时相减导致精度丢失"""
    i = np.arange(len(q))
    j = q.argmax(1)
    left = q.copy()
    left[i, j] = 0.0
    den = left.sum(1)
    assert den.min() > 0
    rest = 1.0 - left
    a = p / rest
    a[i, j] = 0
    val = q * (a.sum(1, keepdims=True) - a) + left * (p[i, j] / den)[:, None]
    rest[i, j] = den
    return (val, rest)


def loss(p, t, s):
    """精确计算条件损失及关于分数的导数"""
    q = softmax(s, axis=1)
    pred, rem = marginal(p, q)
    ce = (p * np.log(rem) - t * np.log(q.clip(min=1e-290))).sum(1)
    return (ce, pred - t)


def solve(x, p, t):
    """最小化平均条件交叉熵，只拟合少量共享斜率"""

    def calc(c):
        """求一次精确损失与参数梯度"""
        logits = np.einsum('i,ijk->jk', c, x)
        ce, g = loss(p, t, logits)
        return ((ce.sum() + 0.5 * c @ c) / len(p), (np.einsum('ijk,jk->i', x, g) + c) / len(p))
    x0 = np.zeros(len(x))
    x0[0] = 1
    opt = minimize(calc, x0, jac=True, method='L-BFGS-B', options=dict(maxiter=45, ftol=1e-10, gtol=1e-06))
    assert np.isfinite(opt.x).all()
    return (np.r_[opt.x, np.zeros(4 - len(x))], opt.nit, np.linalg.norm(opt.jac))
