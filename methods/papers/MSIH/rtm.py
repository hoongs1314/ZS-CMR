"""M3R++ RTM, Eqs. 1–6, on a frozen CLIP ViT token stream."""
import torch
from torch.nn import functional as F


def cls_patch_scores(block, sequence):
    """sequence: batch x (CLS + patches) x width; softmax uses all keys including CLS."""
    attn = block.attn
    x = block.ln_1(sequence)
    n, length, width = x.shape
    h = attn.num_heads
    depth = width // h
    qw, kw, _ = attn.in_proj_weight.chunk(3)
    qb, kb, _ = attn.in_proj_bias.chunk(3)
    q = F.linear(x[:, :1], qw, qb).reshape(n, 1, h, depth).transpose(1, 2)
    k = F.linear(x, kw, kb).reshape(n, length, h, depth).transpose(1, 2)
    logits = (q @ k.transpose(-1, -2)) * depth ** -0.5
    return logits.softmax(-1).mean(1)[:, 0, 1:]


def full_rtm(sequence, scores, partner):
    batch, length, _ = sequence.shape
    device = sequence.device
    row = torch.arange(batch, device=device)[:, None]
    patches = sequence[:, 1:]
    order = torch.rand(batch, length - 1, device=device).argsort(1)
    b_patches = patches[partner[:, None], order]
    b_scores = scores[partner[:, None], order]
    keep_a = scores > b_scores
    mixed = torch.where(keep_a.unsqueeze(-1), patches, b_patches)
    cls = sequence[:, :1] + sequence[partner, :1]
    mass_a = (keep_a * scores).sum(1)
    mass_b = (~keep_a * b_scores).sum(1)
    weight_b = mass_b / (mass_a + mass_b)
    raw_shuffle = torch.rand(batch, device=device) < 0.5
    raw_order = torch.rand(batch, length - 1, device=device).argsort(1)
    raw_order = torch.where(raw_shuffle[:, None], raw_order, torch.arange(length - 1, device=device))
    raw = torch.cat((sequence[:, :1], patches[row, raw_order]), dim=1)
    return raw, torch.cat((cls, mixed), dim=1), weight_b, keep_a, raw_shuffle


def partners_for_labels(labels):
    # Each partner has a different seen-label vector. Multiple labels may be shared.
    different = (labels[:, None] != labels[None]).any(-1)
    if not different.any(1).all():
        raise ValueError("batch has only one seen-label pattern")
    return torch.rand(different.shape, device=labels.device).masked_fill(~different, -1).argmax(1)


def encoded(model, raw, mixed):
    # Combine once before BatchNorm exactly as the original MSIH augmented branch does.
    heads = F.normalize(torch.cat((raw, mixed), 0), dim=-1)
    selected = heads[:, model.hard_mask.bool(), :]
    code = torch.tanh(model.hash(model.mask(selected).sum(1)) * model.alpha)
    return code, model.restore_hash(code)


class LayerCache:
    """Cache unmodified fp32 ViT states for the 5,000 rows of a single training fold."""

    def __init__(self, rows, paths, extractor, ext, pool, device):
        self.extractor = extractor
        self.ext = ext
        self.device = device
        self.v = extractor.model.visual
        self.blocks = self.v.transformer.resblocks
        self.layers = len(self.blocks) - 1
        self.states = []
        self.parts = None
        batch_start = 0
        def save_state(layer):
            def capture(block, args):
                x = args[0].transpose(0, 1)
                if len(self.states) == layer:
                    self.states.append(torch.empty((len(rows), *x.shape[1:]), dtype=x.dtype))
                self.states[layer][batch_start:batch_start+len(x)].copy_(x)
            return capture
        handles = [block.register_forward_pre_hook(save_state(i)) for i,block in enumerate(self.blocks[:-1])]
        try:
            for batch_start in range(0,len(rows),32):
                images = torch.stack(list(pool.map(ext.preprocess_image, paths[batch_start:batch_start+32]))).to(device)
                extractor.images(images)
                heads = torch.stack(extractor.parts["image"], 1)
                if self.parts is None:
                    self.parts = torch.empty((len(rows), *heads.shape[1:]), dtype=heads.dtype)
                self.parts[batch_start:batch_start+len(images)].copy_(heads)
        finally:
            for h in handles:
                h.remove()

    @torch.no_grad()
    def augmented(self, ids, partner, layer):
        x = self.states[layer][ids].to(self.device)
        scores = cls_patch_scores(self.blocks[layer], x)
        raw, mixed, weight_b, keep, shuffled = full_rtm(x, scores, partner)
        assert torch.isfinite(weight_b).all() and weight_b.min() >= 0 and weight_b.max() <= 1
        # Before the splice the raw CLS follows A; the mixed CLS is A+B (Eq. 3/§III-B).
        # Its pre-splice head residuals are therefore the sums from both source prefixes.
        prefix = self.parts[ids, :layer].to(self.device) if layer else None
        batch = len(ids)
        outputs=[]
        for seq, is_mixed in ((raw,False),(mixed,True)):
            pieces=[]
            for start in range(0,batch,32):
                end=min(start+32,batch)
                y=seq[start:end].transpose(0,1)
                e=self.extractor
                e.parts['image']=[]
                e.positions['image']=torch.zeros(end-start,dtype=torch.long,device=self.device)
                for block in list(self.blocks)[layer:]:
                    y=block(y)
                residual=y[0]
                global_feature=self.v.ln_post(residual) @ self.v.proj
                pre=[]
                if layer:
                    value=prefix[start:end]
                    if is_mixed:
                        value=value+prefix[partner[start:end]]
                    pre=list(value.unbind(1))
                all_parts=pre+e.parts['image']
                assert len(all_parts)==len(self.blocks)
                pieces.append(self.ext.project_heads(all_parts,residual,self.v.ln_post,self.v.proj,global_feature,
                              global_feature.new_full((end-start,),seq.shape[1])))
            outputs.append(torch.cat(pieces))
        return outputs[0], outputs[1], weight_b, keep, shuffled

