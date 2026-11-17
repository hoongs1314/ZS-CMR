"""独立乘积量化模块；输入普通浮点矩阵，不依赖网络、ITQ或实验评价器。"""
import numpy as np


class ProductQuantizer:
    def __init__(self, subspaces=4, centroids=256, iterations=50, seed=2024):
        self.subspaces = int(subspaces)
        self.centroids = int(centroids)
        self.iterations = int(iterations)
        self.seed = int(seed)
        if self.subspaces < 1 or not 2 <= self.centroids <= 256 or self.iterations < 1:
            raise ValueError('需要正数子空间/迭代数，码本大小范围为2到256')

    @property
    def code_bits(self):
        return self.subspaces * int(np.ceil(np.log2(self.centroids)))

    def fit(self, x):
        from sklearn.cluster import KMeans
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] % self.subspaces or len(x) < self.centroids or not np.isfinite(x).all():
            raise ValueError('输入维度须整除子空间数，训练样本数须不少于码字数，且输入有限')
        self.dimension = x.shape[1]
        width = self.dimension // self.subspaces
        books, self.history = [], []
        for m in range(self.subspaces):
            # 固定单次k-means++初始化；只允许调用者传入训练矩阵。
            model = KMeans(n_clusters=self.centroids, init='k-means++', n_init=1,
                           max_iter=self.iterations, random_state=self.seed+m, algorithm='lloyd')
            model.fit(x[:, m*width:(m+1)*width])
            books.append(model.cluster_centers_)
            self.history.append(dict(inertia=float(model.inertia_), iterations=int(model.n_iter_)))
        self.codebooks = np.asarray(books)
        return self

    def distance_tables(self, queries):
        q = np.asarray(queries, dtype=np.float64)
        if q.ndim != 2 or q.shape[1] != self.codebooks.shape[0]*self.codebooks.shape[2] or not np.isfinite(q).all():
            raise ValueError('查询维度与码本不符或包含非有限值')
        q = q.reshape(len(q), self.subspaces, -1)
        # 直接求差平方，避免范数展开的消减误差改变相等距离。
        return np.square(q[:, :, None, :] - self.codebooks[None]).sum(-1)

    def encode(self, x, batch_size=1024):
        return np.concatenate([self.distance_tables(x[i:i+batch_size]).argmin(-1).astype(np.uint8)
                               for i in range(0, len(x), batch_size)])

    def decode(self, codes):
        codes = np.asarray(codes)
        return np.concatenate([self.codebooks[m, codes[:, m]] for m in range(self.subspaces)], axis=1)

    def adc(self, queries, gallery_codes):
        """浮点查询到压缩候选的平方欧氏距离；调用者控制查询批大小。"""
        tables = self.distance_tables(queries)
        return sum(tables[:, m, gallery_codes[:, m]] for m in range(self.subspaces))

    def save(self, path):
        with open(path, 'xb') as f:
            np.savez(f, codebooks=self.codebooks, subspaces=self.subspaces,
                     centroids=self.centroids, iterations=self.iterations, seed=self.seed)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            obj = cls(*(int(z[k]) for k in ['subspaces','centroids','iterations','seed']))
            obj.codebooks = z['codebooks']
            obj.dimension = obj.codebooks.shape[0]*obj.codebooks.shape[2]
        return obj
