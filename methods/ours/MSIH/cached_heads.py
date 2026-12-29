"""以只读方式复用逐样本冻结 CLIP 特征。参数由调用方显式指定。"""
import hashlib
import json
import numpy as np
import torch
from gzsl_data import FrozenHeadSource
from methods.papers.MSIH.feature_prep import extract_msih_features as ext
# 签名标识的是生成 FP32 行的原版提取器，不把新读取器误认作缓存作者。
PRODUCER = '52ea54ae4ed44db2bfbd8319416ea0837cba6dadc9c2959a80e3bca04c4177ab'
IMAGE_WIDTH = 144 * 64 + 768 + 512
TEXT_WIDTH = 96 * 64 + 512 + 512 + 1
CUT = 262144


def project(values, attn):
    """沿用原提取器逐头输出投影"""
    out = torch.einsum('bhd,ohd->bho', values, attn.out_proj.weight.reshape(attn.embed_dim, attn.num_heads, 64))
    if attn.out_proj.bias is not None:
        out = out + attn.out_proj.bias[None, None, :] / attn.num_heads
    return out


def matrix(path, count, width):
    """按原始行宽检查单个分片，以只读模式映射。"""
    if count <= 0 or path.stat().st_size != count * width * 4:
        raise ValueError(f'冻结特征长度不符 {path.name}')
    return np.memmap(path, dtype=np.float32, mode='r', shape=(count, width))


class TextShards:
    """按描述序号读取分片，不改变输入顺序。"""

    def __init__(self, folder, extra, count):
        """复用原 COCO 文本切点。"""
        self.left = matrix(folder / 'texts0.fp32', CUT, TEXT_WIDTH)
        self.right = matrix(extra / 'texts1.fp32', count - CUT, TEXT_WIDTH)

    def __getitem__(self, ids):
        """按原序取回当前批次，支持跨越分片边界。"""
        left = ids < CUT
        values = np.empty((len(ids), TEXT_WIDTH), np.float32)
        values[left] = self.left[ids[left]]
        values[~left] = self.right[ids[~left] - CUT]
        return values


class CachedHeads(FrozenHeadSource):
    """复用已验证的冻结特征，不生成或修复任何缓存。"""

    def __init__(self, folder, fold, device, cache, extra):
        """核对上游数据、原提取器、行号、描述偏移和文件长度。"""
        super().__init__(folder, fold, device)
        self.rows = np.sort(self.split['eligible'])
        self.offsets = np.r_[0, np.cumsum([len(self.samples[int(i)]['texts']) for i in self.rows])]
        expected = {k: v for k, v in self.fingerprint.items() if k != 'fold'}
        expected['rows'] = hashlib.sha256(self.rows.tobytes() + self.offsets.tobytes()).hexdigest()
        expected['reader'] = PRODUCER
        raw = (cache / 'verified.json').read_bytes()
        if json.loads(raw) != expected:
            raise ValueError('冻结输入元数据不匹配')
        self.fingerprint.update(cache=hashlib.sha256(raw).hexdigest(), sharded=extra is not None)
        self.images_fp = matrix((extra or cache) / 'images.fp32', len(self.rows), IMAGE_WIDTH)
        count = int(self.offsets[-1])
        if extra is None:
            self.text_fp = matrix(cache / 'texts.fp32', count, TEXT_WIDTH)
        else:
            self.text_fp = TextShards(cache, extra, count)
        self.model = ext.load_encoder(self.weight, self.device)
        self.encoder = ext.HeadExtractor(self.model)
        # 仅核对许可训练行，内层不为校验读取正式查询。
        ids = self.split['inner_train'][:48]
        direct = next(super().batches(ids))
        if not all((torch.equal(a, b) for a, b in zip(self.replay(ids), direct[:4]))):
            raise ValueError('缓存抽查与原提取器不一致，禁止自动回退')

    def locations(self, ids):
        """把全局样本行映射到图像和全部描述"""
        ix = np.searchsorted(self.rows, ids)
        assert np.array_equal(self.rows[ix], ids)
        lengths = self.offsets[ix + 1] - self.offsets[ix]
        text_ix = np.arange(lengths.sum()) + np.repeat(self.offsets[ix] - lengths.cumsum() + lengths, lengths)
        return (ix, text_ix, lengths.tolist())

    @torch.no_grad()
    def restore(self, data, image):
        """使用原模型参数和原函数重建 MSIH 浮点输入"""
        packed = torch.from_numpy(data).to(self.device)
        if image:
            blocks = self.model.visual.transformer.resblocks
            ln, proj = (self.model.visual.ln_post, self.model.visual.proj)
            values, residual, features = packed.split((9216, 768, 512), 1)
            lengths = features.new_full((len(data),), 197)
        else:
            blocks = self.model.transformer.resblocks
            ln, proj = (self.model.ln_final, self.model.text_projection)
            values, residual, features, lengths = packed.split((6144, 512, 512, 1), 1)
            lengths = lengths.flatten()
        values = values.contiguous().view(len(data), 12, -1, 64)
        parts = [project(values[:, i].contiguous(), block.attn) for i, block in enumerate(blocks)]
        heads = ext.project_heads(parts, residual.contiguous(), ln, proj, features.contiguous(), lengths)
        return (heads.cpu(), features.cpu())

    def replay(self, ids):
        """保持每 48 条描述计算及逐图取均值的次序"""
        ix, tx, lengths = self.locations(ids)
        ih, ig = self.restore(self.images_fp[ix], True)
        parts = [self.restore(self.text_fp[tx[i:i + 48]], False) for i in range(0, len(tx), 48)]
        th, tg = [torch.stack([a.mean(0) for a in torch.cat(v).split(lengths)]) for v in zip(*parts)]
        return (ih, th, ig, tg)

    def batches(self, rows, size=48):
        """沿用原实现的固定图文批量。"""
        if size != 48:
            raise ValueError('冻结缓存须按 48 行读取')
        for start in range(0, len(rows), size):
            ids = rows[start:start + size]
            features = self.replay(ids)
            if not all((torch.isfinite(x).all() for x in features)):
                raise ValueError('冻结输入出现非有限值')
            yield (*features, torch.from_numpy(self.labels[ids].astype(np.float32)), torch.arange(start, start + len(ids)))
