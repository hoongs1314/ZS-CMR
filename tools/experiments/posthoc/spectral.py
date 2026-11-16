"""Spectral Hashing的共享图文适配；单轴谱函数，训练区间固定。"""
import numpy as np
from .features import paired, matrix


class SpectralHash:
    def __init__(self, bits):
        self.bits = int(bits)

    def fit(self, image, text):
        image, text = paired(image, text, self.bits)
        x = np.concatenate([image, text]).astype(np.float64)
        self.mean = x.mean(0)
        centered = x-self.mean
        values, vectors = np.linalg.eigh(centered.T @ centered / (len(x)-1))
        order = np.argsort(-values, kind='stable')
        # 零方差方向没有可定义的区间，不从数值噪声生成bit。
        active = order[values[order] > max(float(values.max())*1e-12, np.finfo(float).eps)]
        if not len(active):
            raise ValueError('SH训练特征无有效方差')
        self.pc = vectors[:, active[:min(self.bits, x.shape[1])]]
        pivots = np.argmax(np.abs(self.pc), axis=0)
        self.pc *= np.where(self.pc[pivots, np.arange(self.pc.shape[1])] >= 0, 1., -1.)
        projected = centered @ self.pc
        eps = np.finfo(float).eps
        self.lower = projected.min(0)-eps
        self.upper = projected.max(0)+eps
        ranges = self.upper-self.lower
        max_mode = np.ceil((self.bits+1)*ranges/ranges.max()).astype(int)
        candidates = [(axis, freq) for axis, count in enumerate(max_mode) for freq in range(1, count)]
        # 原始实现排除常数函数，按频率平方选最小特征值；同值按轴/频率顺序。
        candidates.sort(key=lambda af: (np.pi*af[1]/ranges[af[0]])**2)
        if len(candidates) < self.bits:
            raise ValueError('可用谱函数不足')
        chosen = np.asarray(candidates[:self.bits])
        self.axes, self.frequencies = chosen[:, 0], chosen[:, 1]
        self.history = dict(fit_vectors=len(x), active_rank=len(active), pca_dimensions=self.pc.shape[1])
        return self

    def encode(self, x):
        x = matrix(x).astype(np.float64)
        projected = (x-self.mean) @ self.pc
        phase = (projected[:, self.axes]-self.lower[self.axes]) * (np.pi*self.frequencies/(self.upper-self.lower)[self.axes])
        return np.where(np.sin(phase+np.pi/2) >= 0, 1, -1).astype(np.int8)

    def outside_fraction(self, x):
        z = (matrix(x).astype(np.float64)-self.mean) @ self.pc
        return float(np.any((z<self.lower)|(z>self.upper), axis=1).mean())

    def save(self, path):
        with open(path, 'xb') as f:
            np.savez(f, bits=self.bits, mean=self.mean, pc=self.pc, lower=self.lower,
                     upper=self.upper, axes=self.axes, frequencies=self.frequencies)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            model = cls(int(z['bits']))
            for key in ['mean', 'pc', 'lower', 'upper', 'axes', 'frequencies']:
                setattr(model, key, z[key])
        return model
