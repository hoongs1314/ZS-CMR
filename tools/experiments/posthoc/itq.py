"""共享 PCA-ITQ：只拟合训练图文，保持原连续空间的跨模态对齐。"""
import numpy as np
from .features import paired, matrix


class ITQHash:
    def __init__(self, bits, iterations=50, seed=2024):
        self.bits, self.iterations, self.seed = int(bits), int(iterations), int(seed)
        if self.bits < 1 or self.iterations < 1:
            raise ValueError('ITQ码长和迭代数必须为正数')

    def fit(self, image, text):
        image, text = paired(image, text, self.bits)
        x = np.concatenate([image, text]).astype(np.float64)
        if self.bits > x.shape[1]:
            raise ValueError('PCA-ITQ码长不能超过输入特征维度')
        self.mean = x.mean(0)
        centered = x-self.mean
        values, vectors = np.linalg.eigh(centered.T @ centered)
        order = np.argsort(-values, kind='stable')
        rank = int(np.sum(values > max(float(values.max())*1e-12, np.finfo(float).eps)))
        if self.bits > rank:
            raise ValueError(f'PCA-ITQ码长{self.bits}超过训练特征有效秩{rank}')
        self.pc = vectors[:, order[:self.bits]]
        pivots = np.argmax(abs(self.pc), axis=0)
        self.pc *= np.where(self.pc[pivots, np.arange(self.bits)] >= 0, 1., -1.)
        v = centered @ self.pc
        # 沿用仓库CLIP基线的QR初始化；与作者SVD初始化的差异写入README。
        rng = np.random.RandomState(self.seed)
        self.rotation = np.linalg.qr(rng.normal(size=(self.bits, self.bits)))[0]
        objectives = []
        for _ in range(self.iterations):
            binary = np.where(v @ self.rotation >= 0, 1., -1.)
            u, _, vt = np.linalg.svd(v.T @ binary, full_matrices=False)
            self.rotation = u @ vt
            objectives.append(float(np.square(binary-v @ self.rotation).sum()))
        self.history = dict(fit_vectors=len(x), active_rank=rank, objectives=objectives)
        return self

    def encode(self, x):
        z = (matrix(x).astype(np.float64)-self.mean) @ self.pc @ self.rotation
        return np.where(z >= 0, 1, -1).astype(np.int8)

    def save(self, path):
        with open(path, 'xb') as f:
            np.savez(f, bits=self.bits, iterations=self.iterations, seed=self.seed,
                     mean=self.mean, pc=self.pc, rotation=self.rotation)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            model = cls(int(z['bits']), int(z['iterations']), int(z['seed']))
            for key in ['mean', 'pc', 'rotation']:
                setattr(model, key, z[key])
        return model
