"""仅从训练样本拟合的 RBF 核映射，以及作者式缺失标签构造。"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.distance import cdist

@dataclass
class KernelMap:
    mean: np.ndarray
    anchors: np.ndarray
    sigma: float
    kernel_mean: np.ndarray

    @classmethod
    def fit(cls, train, n_anchors=1000, seed=2021):
        train = np.asarray(train,dtype=float)
        if not 1 <= n_anchors <= len(train):
            raise ValueError("锚点数量必须 <= 允许训练的样本数")
        mean = train.mean(0)
        centered = train-mean
        idx = np.random.default_rng(seed).choice(len(train),n_anchors,replace=False)
        anchors = centered[idx].copy()
        d = cdist(centered,anchors,"sqeuclidean")
        sigma = float(d.mean())
        if sigma <= 0:
            raise ValueError("训练特征全部相同，无法按作者公式计算核带宽")
        k = np.exp(-d/(2*sigma))
        km = k.mean(0)
        # demo 在 Kernelize 中心化之后又中心化一次，保留数值层面的残差修正。
        km = km+(k-km).mean(0)
        return cls(mean,anchors,sigma,km)

    def transform(self, features):
        distance = cdist(np.asarray(features,dtype=float)-self.mean,self.anchors,"sqeuclidean")
        return np.exp(-distance/(2*self.sigma))-self.kernel_mean

    def state(self,prefix):
        return {prefix+"_mean":self.mean,prefix+"_anchors":self.anchors,
                prefix+"_sigma":self.sigma,prefix+"_kernel_mean":self.kernel_mean}

    @classmethod
    def from_state(cls,state,prefix):
        return cls(*(state[prefix+"_"+name] for name in ("mean","anchors","sigma","kernel_mean")))


def make_missing(labels, ratio=0., seed=2024):
    """先选 ratio 的训练样本，再在所选子矩阵中遮蔽 ratio 的标签项。
    因而全训练池缺失比例约为 ratio²；同时遮蔽正/负标签，使用 -1。
    单个比例的随机实现；多个比例的嵌套样本名单由 make_missing_family 提供。
    """
    return make_missing_family(labels,[ratio],seed)[ratio]


def make_missing_family(labels, ratios=(.2,.4,.6), seed=2024):
    labels = np.asarray(labels)
    if not all(0 <= r < 1 for r in ratios):
        raise ValueError("缺失比例须处于 [0,1)")
    rng=np.random.default_rng(seed)
    order=rng.permutation(len(labels))
    result={}
    for ratio in sorted(ratios):
        m=int(np.floor(ratio*len(labels)+.5))
        missing=np.sort(order[:m])
        complete=np.setdiff1d(np.arange(len(labels)),missing)
        observed=labels[missing].astype(float,copy=True)
        flat=observed.ravel(order="F").copy()
        count=int(np.floor(ratio*flat.size+.5))
        if count:
            flat[rng.choice(flat.size,count,replace=False)]=-1.
        result[ratio]=(complete,missing,flat.reshape(observed.shape,order="F"))
    return result
