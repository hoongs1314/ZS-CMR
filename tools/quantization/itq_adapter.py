"""文件适配器：读取ITQ保存的参数，仅输出sign之前的连续表示。"""
import numpy as np


class ITQProjection:
    def __init__(self, parameter_file):
        with np.load(parameter_file, allow_pickle=False) as z:
            self.mean, self.pc, self.rotation = (z[k] for k in ['mean','pc','rotation'])

    def transform(self, x):
        # 与原ITQ编码器使用相同的float64运算和乘法顺序，不再取符号。
        return (np.asarray(x, dtype=np.float64)-self.mean) @ self.pc @ self.rotation
