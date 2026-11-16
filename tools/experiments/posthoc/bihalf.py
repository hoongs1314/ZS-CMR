"""Bi-half共享线性头：冻结输入，作者梯度与余弦保持损失，混合模态配对。"""
import numpy as np
import torch
from torch import nn
from .features import paired, matrix


class BiHalfFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, gamma):
        order = torch.argsort(u, dim=0, descending=True, stable=True)
        target = torch.full_like(u, -1)
        target[:len(u)//2] = 1
        b = torch.zeros_like(u).scatter_(0, order, target)
        ctx.save_for_backward(u, b)
        ctx.gamma = gamma
        return b

    @staticmethod
    def backward(ctx, grad):
        u, b = ctx.saved_tensors
        # 对照作者Flickr25k.py：不附加gamma或batch大小的二次缩放。
        return grad + ctx.gamma*(u-b)/b.numel(), None


class BiHalfHash:
    def __init__(self, bits, epochs=100, batch_size=32, lr=1e-4, gamma=6., seed=2024):
        self.bits, self.epochs, self.batch_size = int(bits), int(epochs), int(batch_size)
        self.lr, self.gamma, self.seed = float(lr), float(gamma), int(seed)
        if self.epochs < 1 or self.batch_size < 8 or self.batch_size % 8 or self.lr <= 0:
            raise ValueError('epochs/lr须为正，batch-size须为8的正倍数')

    def fit(self, image, text, device='cpu'):
        image, text = paired(image, text, self.bits)
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        head = nn.Linear(image.shape[1], self.bits).to(device)
        initial = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        i = torch.as_tensor(image, dtype=torch.float32, device=device)
        t = torch.as_tensor(text, dtype=torch.float32, device=device)
        optimizer = torch.optim.SGD(head.parameters(), lr=self.lr, momentum=.9, weight_decay=5e-4)
        n_pairs = self.batch_size//2
        quarter = n_pairs//4
        steps = int(np.ceil(2*len(image)/self.batch_size))
        self.history = []
        for epoch in range(self.epochs):
            rate = self.lr * .1**(epoch//60)
            for group in optimizer.param_groups:
                group['lr'] = rate
            losses = []
            for _ in range(steps):
                a = rng.integers(len(image), size=n_pairs)
                b = rng.integers(len(image), size=n_pairs)
                # II:TT:IT=1:1:2；两侧拼成的32向量恰含16图像+16文本。
                left = torch.cat([i[a[:quarter]], t[a[quarter:2*quarter]], i[a[2*quarter:]]])
                right = torch.cat([i[b[:quarter]], t[b[quarter:2*quarter]], t[b[2*quarter:]]])
                u = head(torch.cat([left, right]))
                binary = BiHalfFunction.apply(u, self.gamma)
                target = nn.functional.cosine_similarity(left, right)
                prediction = nn.functional.cosine_similarity(binary[:n_pairs], binary[n_pairs:])
                loss = nn.functional.mse_loss(prediction, target)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Bi-half损失非有限值')
                optimizer.zero_grad(); loss.backward(); optimizer.step()
                losses.append(float(loss.detach().cpu()))
            self.history.append(dict(epoch=epoch+1, loss=float(np.mean(losses)), lr=rate, steps=steps))
        self.weight = head.weight.detach().cpu().numpy().copy()
        self.bias = head.bias.detach().cpu().numpy().copy()
        self.parameter_change_l2 = float(np.sqrt(sum(float(((head.state_dict()[k].cpu()-v)**2).sum()) for k,v in initial.items())))
        if not np.isfinite(self.weight).all() or not np.isfinite(self.bias).all() or self.parameter_change_l2 == 0:
            raise FloatingPointError('Bi-half参数未有效更新')
        return self

    def encode(self, x):
        # 测试时只执行已保存线性层+固定阈值；绝不调用批内排序的BiHalfFunction。
        h = matrix(x).astype(np.float64) @ self.weight.astype(np.float64).T + self.bias
        return np.where(h >= 0, 1, -1).astype(np.int8)

    def save(self, path):
        with open(path, 'xb') as f:
            np.savez(f, bits=self.bits, weight=self.weight, bias=self.bias)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            model = cls(int(z['bits']))
            model.weight, model.bias = z['weight'], z['bias']
        return model
