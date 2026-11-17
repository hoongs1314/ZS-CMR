"""一层 Anchor Graph Hashing；对应作者 OneLayerAGH_Train/Test 的谱映射。"""
import numpy as np
from .features import paired, matrix


def nearest(x, anchors, neighbors):
    # 不构造样本×样本图；分块限制样本×锚点距离的峰值内存。
    positions, distances = [], []
    for start in range(0, len(x), 1024):
        block = x[start:start+1024]
        d = np.maximum(np.sum(block*block, axis=1)[:, None]
                       + np.sum(anchors*anchors, axis=1)[None, :] - 2*block @ anchors.T, 0.)
        at = np.argsort(d, axis=1, kind='stable')[:, :neighbors]
        positions.append(at)
        distances.append(np.take_along_axis(d, at, axis=1))
    return np.concatenate(positions), np.concatenate(distances)


class AnchorGraphHash:
    def __init__(self, bits, anchors=300, neighbors=2, iterations=20, seed=2024):
        self.bits, self.n_anchors, self.neighbors = int(bits), int(anchors), int(neighbors)
        self.iterations, self.seed = int(iterations), int(seed)
        if not (0 < self.bits < self.n_anchors and 0 < self.neighbors <= self.n_anchors and self.iterations > 0):
            raise ValueError('AGH需要0<bits<anchors、1<=neighbors<=anchors和正迭代数')

    def affinity(self, x):
        at, d = nearest(x, self.anchors, self.neighbors)
        # 减去行最小距离与原始exp(-d/sigma²)归一化等价，避免远离训练域时下溢。
        weights = np.exp(-(d-d[:, :1]) / self.sigma**2)
        weights /= weights.sum(1, keepdims=True)
        z = np.zeros((len(x), len(self.anchors)), dtype=np.float64)
        np.put_along_axis(z, at, weights, axis=1)
        return z

    def fit(self, image, text):
        image, text = paired(image, text, self.bits)
        x = np.concatenate([image, text]).astype(np.float64)
        if self.n_anchors > len(x) or self.n_anchors > len(np.unique(x, axis=0)):
            raise ValueError('AGH锚点数超过训练特征中的不同向量数')
        rng = np.random.default_rng(self.seed)
        unique = np.unique(x, axis=0)
        self.anchors = unique[rng.choice(len(unique), self.n_anchors, replace=False)].copy()
        for step in range(self.iterations):
            at, d = nearest(x, self.anchors, 1)
            assignments = at[:, 0]
            counts = np.bincount(assignments, minlength=self.n_anchors)
            updated = np.zeros_like(self.anchors)
            np.add.at(updated, assignments, x)
            occupied = counts > 0
            updated[occupied] /= counts[occupied, None]
            # 空簇用当前距离最远的训练点重新初始化；不读取查询/候选特征。
            empty = np.flatnonzero(~occupied)
            if len(empty):
                updated[empty] = x[np.argsort(-d[:, 0], kind='stable')[:len(empty)]]
            converged = np.allclose(updated, self.anchors, rtol=0, atol=1e-8)
            self.anchors = updated
            if converged:
                break
        _, d = nearest(x, self.anchors, self.neighbors)
        self.sigma = float(np.sqrt(d[:, -1]).mean())
        if self.sigma <= np.finfo(float).eps:
            raise ValueError('AGH训练带宽为零')
        z = self.affinity(x)
        degree = z.sum(0)
        if np.any(degree <= 0):
            raise ValueError('AGH存在无连接锚点，请核对训练特征或锚点设置')
        inv = degree**-.5
        m = (z.T @ z)*inv[:, None]*inv[None, :]
        values, vectors = np.linalg.eigh(m)
        # 作者代码排除>=1-1e-3的平凡分量；数值零不作有效谱方向。
        active = np.flatnonzero((values > 1e-12) & (values < 1-1e-3))[::-1]
        if len(active) < self.bits:
            raise ValueError(f'AGH仅有{len(active)}个非平凡谱方向，无法生成{self.bits} bit')
        self.eigenvalues = values[active[:self.bits]]
        vectors = vectors[:, active[:self.bits]]
        pivots = np.argmax(abs(vectors), axis=0)
        vectors *= np.where(vectors[pivots, np.arange(self.bits)] >= 0, 1., -1.)
        self.projection = inv[:, None]*vectors / np.sqrt(self.eigenvalues)
        self.history = dict(fit_vectors=len(x), kmeans_iterations=step+1, sigma=self.sigma,
                            active_eigenfunctions=len(active), eigenvalues=self.eigenvalues.tolist())
        return self

    def encode(self, x):
        z = self.affinity(matrix(x).astype(np.float64)) @ self.projection
        return np.where(z >= 0, 1, -1).astype(np.int8)

    def save(self, path):
        with open(path, 'xb') as f:
            np.savez(f, bits=self.bits, n_anchors=self.n_anchors, neighbors=self.neighbors,
                     iterations=self.iterations, seed=self.seed, anchors=self.anchors,
                     sigma=self.sigma, projection=self.projection, eigenvalues=self.eigenvalues)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            model = cls(int(z['bits']), int(z['n_anchors']), int(z['neighbors']), int(z['iterations']), int(z['seed']))
            for key in ['anchors', 'projection', 'eigenvalues']:
                setattr(model, key, z[key])
            model.sigma = float(z['sigma'])
        return model
